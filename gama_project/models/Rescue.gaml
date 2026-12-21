/** Hàng đợi nhiệm vụ, chọn đội, tuần tra và xử lý hiện trường. */
model Rescue

import "Household.gaml"

global {
	// Tham số điều phối
	string sim_mode <- "case1_official_only" among: ["case1_official_only", "with_cs_ml", "with_cs_oracle"];
	int sim_seed <- 42;
	float p_accept_service <- 0.80;
	bool enable_local_packing <- true; // Đối chiếu riêng tác động của lời nhờ tại hiện trường.

	// Tốc độ, tuần tra và cảnh báo tại chỗ
	float VEHICLE_SHALLOW_FACTOR <- 0.5;
	float CONTRIB_SPEED_MPS <- 3.5;
	float CONTRIB_PATROL_SPEED_MPS <- 2.5;
	float OFFICIAL_ROAD_SPEED_MPS <- 5.0;
	float OFFICIAL_PATROL_SPEED_MPS <- 3.5;
	float OFFICIAL_BOAT_SPEED_MPS <- 2.5;
	float PATROL_RADIUS_M <- 100.0;
	float PATROL_VISIBLE_FLOOD_M <- 0.15;
	float FIELD_BROADCAST_RADIUS_M <- 120.0;
	list<string> MAJOR_PATROL_HIGHWAYS <- ["trunk", "primary", "secondary", "tertiary", "trunk_link", "primary_link", "secondary_link", "tertiary_link"];

	// Thoi luong xu ly tac vu (phut) & quy tac hien truong (src/event_rules.py)
	float DUR_HELP_SHELTER <- 12.0;
	float DUR_DELIVER_SUPPLY <- 12.0;
	float DUR_DELIVER_SUPPLY_URGENT <- 18.0;
	float DUR_CLOSE_ROAD <- 6.0;
	float DUR_INFORM_ALERT <- 6.0;
	float FALSE_ALARM_VERIFY_MIN <- 6.0;
	float MISCLASSIFIED_TIME_MULT <- 1.5;

	// Gom trung truc tuyen Matchmaker (khop simulate_online_matchmaker_dedup)
	float DEDUP_RADIUS_M <- 60.0;
	int DEDUP_WINDOW_MIN <- 15;

	// Tra cứu sự cố và quan sát dọc tuyến
	map<string, env_incident> inc_by_id <- [];
	map<string, list<env_incident>> incs_by_target <- [];
	list<household> stopped_on_route <- [];

	// Quan ly Matchmaker & thong ke dong tin
	int next_mission_seq <- 1;
	list<int> matchmaker_known_full_rcs <- [];
	int reports_dedup_merged <- 0;
	int services_created <- 0;
	int services_completed <- 0;
	// Thông tin đã được đội báo về. Khóa theo mục tiêu và việc thực sự làm.
	map<string, mission> confirmed_service <- [];
	map<string, int> patrol_coverage <- [];

	// Bo sinh so gia ngau nhien tat dinh, khong tran 32-bit, tach biet hoan toan giua cac luong
	float det_u01(int k1, int k2, int k3) {
		int p <- 1000003;
		int s0 <- ((abs(k1) mod p) * 31 + (abs(k2) mod p) * 131 + (abs(k3) mod p) * 997 + (abs(sim_seed) mod p) * 521) mod p;
		int s1 <- (s0 * 1009 + 9176) mod p;
		int s2 <- (s1 * 1013 + 31337) mod p;
		return float(s2) / float(p);
	}

	float base_task_duration_min(string svc, int tier) {
		if (svc = "help_shelter") { return DUR_HELP_SHELTER; }
		if (svc = "deliver_supply") { return (tier >= 3) ? DUR_DELIVER_SUPPLY_URGENT : DUR_DELIVER_SUPPLY; }
		if (svc = "close_road") { return DUR_CLOSE_ROAD; }
		return DUR_INFORM_ALERT;
	}

	action add_known_cut_road_global(int rid) {
		if (!(rid in matchmaker_known_cut_roads)) {
			matchmaker_known_cut_roads << rid;
			known_graph_dirty <- true;
		}
		ask official {
			if (!(rid in known_cut_roads)) { known_cut_roads << rid; }
		}
		ask contributor {
			if (!(rid in known_cut_roads)) { known_cut_roads << rid; }
		}
	}

	// Gom trung truc tuyen tai Matchmaker (khop 100% simulate_online_matchmaker_dedup)
	action ingest_crowd_report_in_matchmaker(crowd_report rep) {
		mission matched <- nil;
		list<mission> open_ms <- (mission where (each.status in ["open", "assigned", "handling", "transporting", "unreachable"])) sort_by (-each.seq_id);

		if (sim_mode = "with_cs_ml") {
			// TH2: gom truot cung service_type, cung target_id, <= 60 m, <= 15 phut tu lan nhan gan nhat
			loop m over: open_ms {
				if (m.requested_service = rep.service_type
					and m.target_id = rep.target_id
					and (rep.received_minute - m.last_received_min) <= DEDUP_WINDOW_MIN
					and (m.target_loc distance_to rep.target_loc) <= DEDUP_RADIUS_M) {
					matched <- m;
					break;
				}
			}
		} else {
			// Oracle: duoc phep ghep dung theo su co dang mo cua muc tieu (cung target_id & service_type)
			loop m over: open_ms {
				if (m.requested_service = rep.service_type and m.target_id = rep.target_id) {
					matched <- m;
					break;
				}
			}
		}

		if (matched != nil) {
			reports_dedup_merged <- reports_dedup_merged + 1;
			matched.dedup_count <- matched.dedup_count + 1;
			matched.last_received_min <- rep.received_minute;
			matched.last_observed_min <- max(matched.last_observed_min, rep.observed_minute);
			matched.confidence <- max(matched.confidence, rep.confidence);
			matched.triage_tier <- max(matched.triage_tier, rep.triage_tier);
			matched.report_ids << rep.report_id;
			if (matched.status = "unreachable") {
				matched.status <- "open";
			}
		} else {
			string t_type <- (hh_by_id contains_key rep.target_id) ? "household" : "road";
			string src_lbl <- (sim_mode = "with_cs_oracle") ? "crowd_oracle" : "crowd_ml";
			do create_new_mission(rep.target_id, t_type, rep.subzone, rep.target_loc, src_lbl, rep.service_type, rep.triage_tier, rep.confidence, rep.report_id, rep.received_minute, rep.observed_minute);
		}
	}

	// =========================================================================
	// Tao / cap nhat nhiem vu & Matchmaker (hang doi 2 dau moi bac + Contract Net)
	// =========================================================================
	action create_new_mission(string t_id, string t_type, string sz, point t_loc, string src, string svc, int tier, float conf, string rep_id, int rx_min, int obs_min) {
		create mission {
			seq_id <- next_mission_seq;
			next_mission_seq <- next_mission_seq + 1;
			m_id <- "MIS_" + world.pad_int(seq_id, 5);
			target_id <- t_id;
			target_type <- t_type;
			subzone <- sz;
			target_loc <- t_loc;
			source <- src;
			requested_service <- svc;
			triage_tier <- tier;
			confidence <- conf;
			created_min <- current_minute;
			received_min <- rx_min;
			last_received_min <- rx_min;
			last_observed_min <- obs_min;
			status <- "open";
			if (rep_id != "") {
				report_ids << rep_id;
			}
		}
		services_created <- services_created + 1;
		if (t_type = "household" and !(patrol_coverage contains_key (t_id + "/" + svc))) {
			patrol_coverage[t_id + "/" + svc] <- 1;
		}
		// Danh dau da phat hien doi voi su co thuc tuong ung neu ton tai (phuc vu thong ke detection)
		if (incs_by_target contains_key t_id) {
			loop inc over: incs_by_target[t_id] {
				if (inc.service_type = svc and inc.active_now and !inc.detected) {
					inc.detected <- true;
					inc.detected_min <- current_minute;
					inc.detection_source <- src;
				}
			}
		}
	}

	// Dung cho official_bulletin, patrol_discovery va field_discovery (co nang bac / giao lai neu can)
	action create_or_update_mission(string t_id, string t_type, string sz, point t_loc, string src, string svc, int tier, float conf, string rep_id, bool need_official_only <- false, int seen_node <- -1, bool boat_only <- false) {
		// Khong tao lai nhiem vu dong duong cho doan da duoc chot xong
		if (svc = "close_road" and (road_by_target_id contains_key t_id)) {
			if (road_by_target_id[t_id].is_closed_by_team) { return; }
		}
		mission existing <- first((mission where (each.target_id = t_id and each.requested_service = svc and (each.status in ["open", "assigned", "handling", "transporting", "unreachable"]))) sort_by each.seq_id);
		if (existing != nil) {
			existing.last_observed_min <- current_minute;
			if (seen_node >= 0 and (existing.status in ["open", "unreachable"])) {
				existing.meeting_node <- seen_node;
				existing.target_loc <- t_loc;
			}
			int old_tier <- existing.triage_tier;
			existing.triage_tier <- max(existing.triage_tier, tier);
			if (need_official_only) { existing.requires_official <- true; }
			if (boat_only) { existing.requires_boat <- true; }
			if (existing.status = "unreachable") {
				existing.status <- "open";
			}
			// Neu nang bac khien doi dang phu trach (VD: Contributor cho ca y te bac 3) khong du nang luc -> giao lai!
			if ((existing.triage_tier > old_tier or need_official_only) and existing.status = "assigned" and existing.assigned_team_type = "contributor") {
				if (existing.requires_official or (existing.requested_service = "deliver_supply" and existing.triage_tier >= 3)) {
					contributor c_team <- first(contributor where (each.team_id = existing.assigned_team_id));
					if (c_team != nil and c_team.current_mission = existing) {
						ask c_team { do release_current_mission; }
					}
					existing.assigned_team_id <- "";
					existing.assigned_team_type <- "";
					existing.status <- "open";
				}
			}
			if (incs_by_target contains_key t_id) {
				loop inc over: incs_by_target[t_id] {
					if (inc.service_type = svc and inc.active_now and !inc.detected) {
						inc.detected <- true;
						inc.detected_min <- current_minute;
						inc.detection_source <- src;
					}
				}
			}
		} else {
			do create_new_mission(t_id, t_type, sz, t_loc, src, svc, tier, conf, rep_id, current_minute, current_minute);
			if (need_official_only or seen_node >= 0) {
				mission created_m <- last(mission sort_by each.seq_id);
				created_m.requires_official <- need_official_only;
				created_m.meeting_node <- seen_node;
				created_m.requires_boat <- boat_only;
			}
		}
	}

	// Đối soát sau khi các đội kết thúc bước, kể cả mốc 20h. Không hủy
	// nhiệm vụ đã chuyển sang xử lý tại chỗ hay đang vận chuyển người.
	action reconcile_confirmed_work(list<responder> teams) {
		loop job over: (mission where (each.status in ["open", "unreachable", "assigned"])) {
			string key <- job.target_id + "/" + job.requested_service;
			if (!(confirmed_service contains_key key)) { continue; }
			mission proof <- confirmed_service[key];
			if (job.last_observed_min > proof.completed_min or job.triage_tier > proof.served_tier
				or job.meeting_node != proof.meeting_node) { continue; }
			if (job.status = "assigned") {
				ask teams where (each.current_mission = job and each.state = "en_route") {
					do release_current_mission;
				}
			}
			job.status <- "cancelled";
			job.site_action <- "confirmed_elsewhere";
			job.confirmed_by <- proof.m_id;
			job.completed_min <- current_minute;
		}
	}

	// Chỉ dựa vào trạng thái nhiệm vụ công khai. Đội quan sát tiếp theo
	// trong cùng bước cũng biết tin vừa được đội trước báo về.
	action refresh_patrol_coverage {
		patrol_coverage <- [];
		loop job over: (mission where (each.target_type = "household" and each.status in ["open", "unreachable", "assigned", "handling", "transporting"])) {
			string key <- job.target_id + "/" + job.requested_service;
			int rank <- (job.status in ["open", "unreachable"]) ? 1 : 2;
			if (!(patrol_coverage contains_key key) or patrol_coverage[key] < rank) {
				patrol_coverage[key] <- rank;
			}
		}
	}

	// Chốt tại một đầu đoạn, không cần đi qua chính đoạn đã cắt. Xét các
	// đội bộ trước rồi mới xét xuồng. Khoảng cách chỉ để xếp ứng viên,
	// đội vẫn phải chạy trên đồ thị và kiểm tra thực địa khi đi.
	bool dispatch_road_closure(mission m) {
		road_segment rd <- road_by_target_id[m.target_id];
		loop by_boat over: [false, true] {
			if (!by_boat and m.requires_boat) { continue; }
			list<int> comps <- by_boat ? boat_node_comp : known_open_node_comp;
			official chosen <- nil;
			int dest <- -1;
			float best_dist <- 1e12;
			loop crew over: (official where (each.has_boat = by_boat and each.available_for(m.triage_tier))) {
				int c <- comps[crew.current_node];
				if (c < 0) { continue; }
				loop node_id over: [rd.u_node, rd.v_node] {
					if (comps[node_id] != c) { continue; }
					float d <- crew.location distance_to road_node_pts[node_id];
					if (d < best_dist) {
						chosen <- crew;
						dest <- node_id;
						best_dist <- d;
					}
				}
			}
			if (chosen != nil) {
				ask chosen { do accept_assigned_mission(m, dest); }
				return true;
			}
		}
		return false;
	}

	int target_node_for_mission(mission m) {
		if (m.meeting_node >= 0) { return m.meeting_node; }
		if (m.target_type = "household" and (hh_by_id contains_key m.target_id)) {
			return hh_by_id[m.target_id].home_node;
		}
		if (road_by_target_id contains_key m.target_id) {
			return road_by_target_id[m.target_id].u_node;
		}
		return 0;
	}

	bool mission_contributor_eligible(mission m) {
		// Chi dung thong tin da biet o Matchmaker (khong doc do sau nha hay road_disconn toan cuc truoc khi toi hien truong!)
		if (m.requires_official or m.requires_boat) { return false; }
		if (m.requested_service = "deliver_supply" and m.triage_tier >= 3) { return false; }
		if (m.requested_service = "help_shelter") {
			if (m.target_type != "household" or !(hh_by_id contains_key m.target_id)) { return false; }
			household h <- hh_by_id[m.target_id];
			if (m.meeting_node >= 0 or h.home_road_id in matchmaker_known_cut_roads) { return false; }
			return true;
		}
		return true;
	}

	// Xep hang doi chung dung Muc 3.2: bac 3 -> 2 -> 1; tron 2 dau hang doi theo created_min, hoa dung m_id
	action run_matchmaker_dispatch {
		// Recheck disconnected destinations only after a change of access.
		ask mission where (each.status = "unreachable" and each.failed_revision != access_revision) {
			status <- "open";
		}

		list<mission> dispatch_order <- [];
		loop tier over: [3, 2, 1] {
			list<mission> q_ml <- (mission where (each.status = "open" and each.triage_tier = tier and each.source = "crowd_ml")) sort_by (world.pad_int(int(round((1.0 - max(0.0, min(1.0, each.confidence))) * 1000000.0)), 8) + "_" + world.pad_int(each.created_min, 5) + "_" + world.pad_int(each.seq_id, 6));
			list<mission> q_other <- (mission where (each.status = "open" and each.triage_tier = tier and each.source != "crowd_ml")) sort_by (world.pad_int(each.created_min, 5) + "_" + world.pad_int(each.seq_id, 6));
			int ia <- 0;
			int ib <- 0;
			loop while: (ia < length(q_ml) or ib < length(q_other)) {
				if (ia >= length(q_ml)) {
					dispatch_order << q_other[ib];
					ib <- ib + 1;
				} else if (ib >= length(q_other)) {
					dispatch_order << q_ml[ia];
					ia <- ia + 1;
				} else {
					mission ma <- q_ml[ia];
					mission mb <- q_other[ib];
					if (ma.created_min < mb.created_min or (ma.created_min = mb.created_min and ma.seq_id < mb.seq_id)) {
						dispatch_order << ma;
						ia <- ia + 1;
					} else {
						dispatch_order << mb;
						ib <- ib + 1;
					}
				}
			}
		}

		loop m over: dispatch_order {
			if (m.target_type = "road" and m.requested_service = "close_road") {
				if (dispatch_road_closure(m)) { continue; }
				// Đoạn đã biết bị cắt không giao cho TNV. Nếu chưa biết,
				// giữ khả năng giao qua Contract Net như các tin chưa xác minh.
				if (road_by_target_id[m.target_id].road_id in matchmaker_known_cut_roads) { continue; }
			}
			int t_node <- target_node_for_mission(m);
			int t_known_comp <- known_open_node_comp[t_node];
			int t_boat_comp <- boat_node_comp[t_node];
			bool target_known_cut <- (m.target_type = "road" and (road_by_target_id[m.target_id].road_id in matchmaker_known_cut_roads))
				or (m.target_type = "household" and m.meeting_node < 0 and (hh_by_id[m.target_id].home_road_id in matchmaker_known_cut_roads));

			// Last edge is required even if its nearest junction is accessible.
			if (m.target_type = "household" and target_known_cut and !hh_by_id[m.target_id].home_road.boat_navigable) {
				m.status <- "unreachable";
				m.failed_revision <- access_revision;
				continue;
			}
			bool prefer_contributor_first <- (m.triage_tier <= 2) and (m.requested_service in ["deliver_supply", "inform_alert"]) and mission_contributor_eligible(m) and !target_known_cut and t_known_comp >= 0;

			// 0. Doi voi ca ho tro cong dong / ke do bac 2 va canh bao bac 1 tren duong mo: moi TNV qua Contract Net truoc (de danh Official & xuong cho ca bac 3 / co lap)
			if (prefer_contributor_first) {
				list<contributor> cand_cons0 <- (contributor where (each.state = "patrolling" and known_open_node_comp[each.current_node] = t_known_comp)) sort_by (round((each.location distance_to m.target_loc) * 100.0) * 1000.0 + float(each.team_seq));
				if (!empty(cand_cons0)) {
					contributor winner0 <- nil;
					m.dispatch_attempts <- m.dispatch_attempts + 1;
					loop c over: cand_cons0 {
						float u0 <- det_u01(m.seq_id * 17 + m.dispatch_attempts, c.team_seq, 901);
						if (u0 < p_accept_service) {
							winner0 <- c;
							break;
						}
					}
					if (winner0 != nil) {
						ask winner0 { do accept_assigned_mission(m, t_node); }
						continue;
					}
				}
			}

			// 1. Uu tien giao cho Official ranh phu hop (bat buoc uu tien dau cho help_shelter va y te khan bac 3!)
			official chosen_off <- nil;
			if (!m.requires_boat and !target_known_cut and t_known_comp >= 0) {
				list<official> road_offs <- (official where (each.available_for(m.triage_tier) and !each.has_boat and known_open_node_comp[each.current_node] = t_known_comp)) sort_by (round((each.location distance_to m.target_loc) * 100.0) * 1000.0 + float(each.team_seq));
				if (!empty(road_offs)) {
					chosen_off <- road_offs[0];
				}
			}
			if (chosen_off = nil and t_boat_comp >= 0 and (m.target_type != "household" or m.meeting_node >= 0 or hh_by_id[m.target_id].home_road.boat_navigable)) {
				list<official> boat_offs <- (official where (each.state = "patrolling" and each.has_boat and boat_node_comp[each.current_node] = t_boat_comp)) sort_by (round((each.location distance_to m.target_loc) * 100.0) * 1000.0 + float(each.team_seq));
				if (!empty(boat_offs)) {
					chosen_off <- boat_offs[0];
				}
			}
			if (chosen_off = nil and m.target_type = "road" and t_known_comp >= 0) {
				list<official> road_offs2 <- (official where (each.state = "patrolling" and !each.has_boat and known_open_node_comp[each.current_node] = t_known_comp)) sort_by (round((each.location distance_to m.target_loc) * 100.0) * 1000.0 + float(each.team_seq));
				if (!empty(road_offs2)) {
					chosen_off <- road_offs2[0];
				}
			}

			if (chosen_off = nil and m.requires_boat and
				(official count (each.has_boat and boat_node_comp[each.current_node] = t_boat_comp)) = 0) {
				m.status <- "unreachable";
				m.failed_revision <- access_revision;
				continue;
			}
			if (chosen_off != nil) {
				ask chosen_off { do accept_assigned_mission(m, t_node); }
				continue;
			}

			// 2. Neu khong co Official phu hop & TNV du dieu kien (chua thu o buoc 0) -> Giao thuc Contract Net voi p_accept_service
			if (!prefer_contributor_first and mission_contributor_eligible(m) and !target_known_cut and t_known_comp >= 0) {
				list<contributor> cand_cons <- (contributor where (each.available_for(m.triage_tier) and known_open_node_comp[each.current_node] = t_known_comp)) sort_by (round((each.location distance_to m.target_loc) * 100.0) * 1000.0 + float(each.team_seq));
				contributor winner <- nil;
				m.dispatch_attempts <- m.dispatch_attempts + 1;
				loop c over: cand_cons {
					float u <- det_u01(m.seq_id * 17 + m.dispatch_attempts, c.team_seq, 901);
					if (u < p_accept_service) {
						winner <- c;
						break;
					}
				}
				if (winner != nil) {
					ask winner { do accept_assigned_mission(m, t_node); }
				}
			}
		}
	}
}

species crowd_report {
	string report_id;
	int observed_minute;
	int received_minute;
	string service_type;
	int triage_tier;
	float confidence;
	string target_id;
	float target_x;
	float target_y;
	point target_loc;
	string subzone;

	bool obs_checked <- false;
	bool emitted <- false;
	bool suppressed_at_obs <- false;
	bool delivered_to_mm <- false;
}

species mission {
	int seq_id;
	string m_id;
	list<string> report_ids <- [];
	string target_id;
	string target_type;
	string subzone;
	point target_loc;
	string source;
	string requested_service;
	int triage_tier;
	float confidence <- -1.0;

	string assigned_team_id <- "";
	string assigned_team_type <- "";
	int created_min <- 0;
	int received_min <- 0;
	int last_received_min <- 0;
	int last_observed_min <- 0;
	int dispatched_min <- -1;
	int meeting_node <- -1;
	string first_arrival_team_id <- "";
	string first_arrival_site <- "";
	string first_road_end <- "";
	int arrived_min <- -1;
	int last_arrived_min <- -1;
	int completed_min <- -1;
	string status <- "open"; // open, assigned, handling, transporting, completed, false_alarm, stale, reassigned, unreachable, cancelled
	string site_action <- ""; // serve, switch, reassign, verify_empty, stale
	string served_service <- "";
	int served_tier <- 0;
	string confirmed_by <- "";
	float verified_depth <- -1.0;
	string served_incident_id <- "";
	int dedup_count <- 0;
	int failed_revision <- -1;
	int dispatch_attempts <- 0;
	bool requires_official <- false;
	bool requires_boat <- false;
}

// =============================================================================
// Lop cha luc luong ung pho (Official & Contributor dung chung logic hien truong)
// =============================================================================
species responder {
	int team_seq;
	string team_id;
	string team_type; // "official" hoac "contributor"
	bool has_boat <- false;
	string assigned_subzone;
	float base_move_speed;
	float patrol_speed;

	string state <- "patrolling"; // patrolling, en_route, handling, verifying, transporting, local_packing
	int current_node <- 0;
	list<int> known_cut_roads <- [];

	mission current_mission <- nil;
	env_incident active_task <- nil;
	household escorted_hh <- nil;
	rescue_center drop_rc <- nil;
	float work_remaining_min <- 0.0;
	float pack_assist_budget_min <- 0.0;
	list<household> local_requests <- [];
	string alert_contact_id <- "";
	household local_home <- nil;

	// Duong di & cac doan duong THUC TE da di qua trong buoc hien tai (<= 100 m tuan tra, khong bo trong)
	int goal_node <- -1;
	list<road_segment> route_edges <- [];
	list<int> route_next_nodes <- [];
	int route_edge_idx <- 0;
	float edge_progress_m <- 0.0;
	int patrol_step_counter <- 0;
	list<geometry> traversed_segments <- [];

	action release_current_mission {
		if (local_home != nil) {
			local_home.local_end_min <- current_minute;
			local_home <- nil;
		}
		current_mission <- nil;
		active_task <- nil;
		escorted_hh <- nil;
		drop_rc <- nil;
		work_remaining_min <- 0.0;
		pack_assist_budget_min <- 0.0;
		state <- "patrolling";
		route_edges <- [];
		route_next_nodes <- [];
		route_edge_idx <- 0;
		edge_progress_m <- 0.0;
	}

	// Việc kê đồ tại chỗ luôn nhường đội cho nhiệm vụ khẩn cấp.
	bool available_for(int tier) {
		return state = "patrolling" or (tier = 3 and state = "local_packing");
	}

	action accept_assigned_mission(mission m, int t_node) {
		if (local_home != nil) { do release_current_mission; }
		current_mission <- m;
		m.assigned_team_id <- team_id;
		m.assigned_team_type <- team_type;
		if (m.dispatched_min < 0) {
			m.dispatched_min <- current_minute;
		}
		m.status <- "assigned";
		state <- "en_route";
		do plan_route_to_node(t_node);
	}

	action plan_route_to_node(int target_n) {
		goal_node <- target_n;
		route_edges <- [];
		route_next_nodes <- [];
		route_edge_idx <- 0;
		edge_progress_m <- 0.0;
		if (target_n < 0 or current_node = target_n) { return; }

		int my_c <- has_boat ? boat_node_comp[current_node] : known_open_node_comp[current_node];
		int tg_c <- has_boat ? boat_node_comp[target_n] : known_open_node_comp[target_n];
		if (my_c < 0 or my_c != tg_c) { return; }

		if (has_boat) {
			ask world { do ensure_boat_geom_graph; }
		} else {
			ask world { do ensure_known_geom_graph; }
		}
		graph g <- has_boat ? boat_graph : known_open_road_graph;
		if (g = nil) { return; }

		path p <- path_between(g, road_node_pts[current_node], road_node_pts[target_n]);
		if (p != nil and !empty(p.edges)) {
			int cur_n <- current_node;
			loop e_geom over: p.edges {
				road_segment rd <- world.resolve_path_edge(e_geom, cur_n);
				if (rd != nil) {
					int nxt <- (rd.u_node = cur_n) ? rd.v_node : rd.u_node;
					route_edges << rd;
					route_next_nodes << nxt;
					cur_n <- nxt;
				}
			}
		}
	}

	action pick_next_patrol_goal {
		patrol_step_counter <- patrol_step_counter + 1;
		int my_c <- has_boat ? boat_node_comp[current_node] : known_open_node_comp[current_node];
		list<road_segment> cands <- roads_by_subzone[assigned_subzone] where (
			has_boat ? (each.boat_navigable and each.boat_comp_id = my_c) : (!(each.road_id in matchmaker_known_cut_roads) and known_open_node_comp[each.u_node] = my_c)
		);
		if (empty(cands)) {
			cands <- road_segment where (has_boat ? (each.boat_navigable and each.boat_comp_id = my_c) : (!(each.road_id in matchmaker_known_cut_roads) and known_open_node_comp[each.u_node] = my_c));
		}
		if (!empty(cands)) {
			int idx <- int(floor(world.det_u01(team_seq * 37, patrol_step_counter, (team_type = "official" ? 311 : 617)) * length(cands))) mod length(cands);
			do plan_route_to_node(cands[idx].u_node);
		}
	}

	// Di chuyen theo do thi va ghi lai chinh xac tung doan da di qua trong buoc 3 phut
	bool advance_along_route(float nominal_speed, bool escorting_on_foot) {
		traversed_segments <- [];
		float rem_sec <- STEP_SECONDS;
		point prev_pt <- location;

		loop while: (rem_sec > 0.0 and route_edge_idx < length(route_edges)) {
			road_segment rd <- route_edges[route_edge_idx];
			bool edge_ok <- has_boat ? rd.boat_navigable : !rd.is_cut;
			if (!edge_ok) {
				if (rd.is_cut) {
					ask world {
						do add_known_cut_road_global(rd.road_id);
						if (!rd.is_closed_by_team and (rd.is_crit = 1 or rd.is_bridge = 1 or (rd.highway in MAJOR_PATROL_HIGHWAYS))) {
							do create_or_update_mission(rd.target_id, "road", rd.subzone, rd.location, "patrol_discovery", "close_road", 2, -1.0, "");
						}
					}
				}
				return false; // Bi chan boi doan duong thuc su bi cat -> cap nhat tri thuc & tinh lai tuyen
			}

			float eff_spd <- nominal_speed;
			if (escorting_on_foot) {
				// Khi TNV diu ho di bo van tinh toc do di bo (ap dung he so 0.7 cho ho de ton thuong)
				float w_spd <- (rd.road_depth_m > ROAD_SHALLOW_DEPTH_M) ? HH_WALK_SHALLOW_MPS : HH_WALK_DRY_MPS;
				eff_spd <- w_spd * ((escorted_hh != nil and escorted_hh.vulnerable = 1) ? HH_VULN_SPEED_FACTOR : 1.0);
			} else if (has_boat and rd.is_cut) {
				eff_spd <- OFFICIAL_BOAT_SPEED_MPS;
			} else if (rd.road_depth_m > ROAD_SHALLOW_DEPTH_M) {
				// Giam 50% toc do xe tren duong con mo neu ngap > 0.15 m
				eff_spd <- nominal_speed * VEHICLE_SHALLOW_FACTOR;
			}

			float seg_len <- max(1.0, rd.length_m);
			float dist_left <- max(0.0, seg_len - edge_progress_m);
			float can_go <- eff_spd * rem_sec;
			int from_n <- (route_next_nodes[route_edge_idx] = rd.v_node) ? rd.u_node : rd.v_node;
			int to_n <- route_next_nodes[route_edge_idx];
			point p_from <- road_node_pts[from_n];
			point p_to <- road_node_pts[to_n];

			if (can_go >= dist_left) {
				rem_sec <- rem_sec - (dist_left / eff_spd);
				if (edge_progress_m <= 0.001) {
					traversed_segments << rd.shape;
				} else {
					traversed_segments << line([prev_pt, p_to]);
				}
				current_node <- to_n;
				location <- p_to;
				prev_pt <- p_to;
				route_edge_idx <- route_edge_idx + 1;
				edge_progress_m <- 0.0;
			} else {
				edge_progress_m <- edge_progress_m + can_go;
				float ratio <- min(1.0, edge_progress_m / seg_len);
				point p_new <- {p_from.x + (p_to.x - p_from.x) * ratio, p_from.y + (p_to.y - p_from.y) * ratio};
				traversed_segments << line([prev_pt, p_new]);
				location <- p_new;
				prev_pt <- p_new;
				rem_sec <- 0.0;
			}
		}
		return true;
	}

	// Tuan tra: chi phat hien dau hieu vat ly nhin thay doc DUNG cac doan duong da di (<= 100 m)
	// Khong dung buffer(100), khong noi tat dau-cuoi, khong doc co road_disconn toan cuc hay ca y te an!
	action scan_along_traversed_segments {
		if (empty(traversed_segments)) { return; }
		float xmin <- 1e12;
		float xmax <- -1e12;
		float ymin <- 1e12;
		float ymax <- -1e12;
		loop seg over: traversed_segments {
			loop pt over: seg.points {
				if (pt.x < xmin) { xmin <- pt.x; }
				if (pt.x > xmax) { xmax <- pt.x; }
				if (pt.y < ymin) { ymin <- pt.y; }
				if (pt.y > ymax) { ymax <- pt.y; }
			}
		}
		xmin <- xmin - PATROL_RADIUS_M;
		xmax <- xmax + PATROL_RADIUS_M;
		ymin <- ymin - PATROL_RADIUS_M;
		ymax <- ymax + PATROL_RADIUS_M;

		// Dung luoi khong gian 250 m chi duyet cac o giao [xmin..xmax, ymin..ymax] (ket qua 100% dong nhat, nhanh gap ~50x!)
		int bx0 <- int(floor(xmin / SPATIAL_BUCKET_M));
		int bx1 <- int(floor(xmax / SPATIAL_BUCKET_M));
		int by0 <- int(floor(ymin / SPATIAL_BUCKET_M));
		int by1 <- int(floor(ymax / SPATIAL_BUCKET_M));

		// 1. Phat hien duong ngap/bi cat nhin thay truc tiep trong 100 m doc doan vua di
		road_segment best_cut_rd <- nil;
		int best_cut_score <- -1;
		list<int> checked_rids <- [];
		loop bx from: bx0 to: bx1 {
			loop by from: by0 to: by1 {
				string bk <- world.bucket_key(bx, by);
				if (road_buckets contains_key bk) {
					loop rd over: road_buckets[bk] {
						if (rd.is_cut and !rd.is_closed_by_team and !(rd.road_id in checked_rids) and rd.box_xmax >= xmin and rd.box_xmin <= xmax and rd.box_ymax >= ymin and rd.box_ymin <= ymax) {
							checked_rids << rd.road_id;
							bool seen <- false;
							loop seg over: traversed_segments {
								if ((rd.shape distance_to seg) <= PATROL_RADIUS_M) {
									seen <- true;
									break;
								}
							}
							if (seen) {
								if (!(rd.road_id in matchmaker_known_cut_roads)) {
									ask world { do add_known_cut_road_global(rd.road_id); }
								}
								bool major_rd <- (rd.is_crit = 1 or rd.is_bridge = 1 or (rd.highway in MAJOR_PATROL_HIGHWAYS));
								if (major_rd) {
									int sc <- (rd.is_crit = 1 ? 100 : (rd.is_bridge = 1 ? 50 : 10));
									if (sc > best_cut_score) {
										best_cut_score <- sc;
										best_cut_rd <- rd;
									}
								}
							}
						}
					}
				}
			}
		}
		if (best_cut_rd != nil) {
			ask world {
				do create_or_update_mission(best_cut_rd.target_id, "road", best_cut_rd.subzone, best_cut_rd.location, "patrol_discovery", "close_road", 2, -1.0, "");
			}
		}

		// 2. Phat hien ho dan co dau hieu ngap ro tai san (>= 0.15 m) trong 100 m doc doan vua di
		//    Khong nhin xuyen co vulnerable, y te an hay road_disconn toan cuc; xac minh nhu cau that khi tiep can qua assess_site!
		list<household> seen_flooded_hhs <- [];
		// A stopped family can be rediscovered only at the junction actually
		// seen on patrol. No GPS tracking of evacuees by the dispatcher.
		loop h over: stopped_on_route {
			if (h.in_transport or h.sheltered or (h.last_team_verified_min >= 0
				and current_minute - h.last_team_verified_min < 60
				and current_water_level_m - h.last_verified_water_level < 0.30)) { continue; }
			loop seg over: traversed_segments {
				if ((h.location distance_to seg) <= PATROL_RADIUS_M) {
					seen_flooded_hhs << h;
					break;
				}
			}
		}
		loop bx from: bx0 to: bx1 {
			loop by from: by0 to: by1 {
				string bk <- world.bucket_key(bx, by);
				if (hh_buckets contains_key bk) {
					loop h over: hh_buckets[bk] {
						if (!h.sheltered and !h.in_transport and !h.away_from_home and h.home_gx >= xmin and h.home_gx <= xmax and h.home_gy >= ymin and h.home_gy <= ymax) {
							bool seen <- false;
							loop seg over: traversed_segments {
								if ((h.home_loc distance_to seg) <= PATROL_RADIUS_M) {
									seen <- true;
									break;
								}
							}
							if (seen) {
								// Hộ đang chuẩn bị có thể gọi trực tiếp đội đi ngang.
								if (enable_local_packing and !has_boat and h.requests_local_help(false)) { local_requests << h; }
								// Seeing the household does not mean it received a warning.
								if (h.current_depth >= PATROL_VISIBLE_FLOOD_M) {
									// Khong gui lai patrol_discovery cho ho vua duoc doi hien truong xac minh gan day o cung muc nuoc (< +0.30 m trong 60 phut)
									bool recently_checked <- (h.last_team_verified_min >= 0)
										and ((current_minute - h.last_team_verified_min) < 60)
										and ((current_water_level_m - h.last_verified_water_level) < 0.30);
									if (!recently_checked) {
										seen_flooded_hhs << h;
									}
								}
							}
						}
					}
				}
			}
		}
		if (!empty(seen_flooded_hhs)) {
			// Giữ tối đa hai quan sát. Trong cùng bậc khẩn, ưu tiên tin mới
			// rồi đến mục tiêu đang chờ, sau cùng mới tới mục tiêu đã có đội.
			seen_flooded_hhs <- seen_flooded_hhs where (!repeat_supply_sign(each));
			if (empty(seen_flooded_hhs)) { return; }
			seen_flooded_hhs <- seen_flooded_hhs sort_by (-h_depth_key(each));
			seen_flooded_hhs <- seen_flooded_hhs sort_by patrol_rank(each);
			int lim_h <- min(2, length(seen_flooded_hhs));
			loop kh from: 0 to: lim_h - 1 {
				household h <- seen_flooded_hhs[kh];
				int observed_node <- h.away_from_home ? h.current_node : -1;
				point observed_loc <- h.away_from_home ? h.location : h.home_loc;
				string est_svc <- visible_service(h);
				int est_tier <- (est_svc = "help_shelter") ? 3 : 2;
				ask world {
					do create_or_update_mission(h.hh_id, "household", h.subzone, observed_loc, "patrol_discovery", est_svc, est_tier, -1.0, "", false, observed_node);
				}
			}
		}
	}

	string visible_service(household h) {
		return (h.away_from_home or h.current_depth >= HS_NO_REF_OPEN_M) ? "help_shelter" : "deliver_supply";
	}

	// Chỉ lọc suy đoán tiếp tế do thấy cùng dấu hiệu ngập tại nhà đã
	// được tiếp tế. Giữ tin trực tiếp, mức nguy hiểm mới và người mắc kẹt.
	bool repeat_supply_sign(household h) {
		if (visible_service(h) != "deliver_supply") { return false; }
		string key <- h.hh_id + "/deliver_supply";
		if (!(confirmed_service contains_key key)) { return false; }
		float previous <- confirmed_service[key].verified_depth;
		return previous >= PATROL_VISIBLE_FLOOD_M and h.current_depth - previous < 0.30;
	}

	int patrol_rank(household h) {
		string svc <- visible_service(h);
		string key <- h.hh_id + "/" + svc;
		int covered <- (patrol_coverage contains_key key) ? patrol_coverage[key] : 0;
		return (svc = "help_shelter" ? 0 : 3) + covered;
	}

	float h_depth_key(household h) {
		// Waiting in the street is a visible sign. Do not query the depth at an absent family's home.
		float visible <- h.away_from_home ? HS_NO_REF_OPEN_M : h.current_depth;
		return round(visible * 1000.0) * 10000.0 - float(h.hh_seq);
	}

	// Kiem tra nang luc tai hien truong cho cap (service, tier) tai target_id
	bool has_capability_for(string svc, int tier, string t_id) {
		if (team_type = "official") {
			if (svc = "help_shelter" and (hh_by_id contains_key t_id)) {
				household h <- hh_by_id[t_id];
				// Neu ho co the duoc giup len tang tru an toan ngay tai nha -> du nang luc
				if (!h.away_from_home and h.upper_safe_now) {
					return true;
				}
				// Nguoc lai phai co tuyen hop le toi it nhat 1 diem tru con cho
				return pick_drop_shelter_for(h) != nil;
			}
			return true;
		}
		// Contributor: khong lam y te bac 3; chi lam help_shelter khi duong mo, ngap < 0.50 m va toi duoc diem tru (hoac tang tru)
		if (svc = "deliver_supply" and tier >= 3) { return false; }
		if (svc = "help_shelter") {
			if (!(hh_by_id contains_key t_id)) { return false; }
			household h <- hh_by_id[t_id];
			if (h.home_road.is_cut or h.current_depth >= HS_NO_REF_OPEN_M) { return false; }
			if (!h.away_from_home and h.upper_safe_now) {
				return true;
			}
			return pick_drop_shelter_for(h) != nil;
		}
		return true;
	}

	rescue_center pick_drop_shelter_for(household h) {
		int c <- has_boat ? boat_node_comp[current_node] : open_node_comp[current_node];
		if (c < 0) { return nil; }
		map<int, list<int>> comp_map <- has_boat ? boat_comp_rc_ids : open_comp_rc_ids;
		if (!(comp_map contains_key c)) { return nil; }
		list<rescue_center> valid <- [];
		loop rid over: comp_map[c] {
			rescue_center rc <- rc_by_id[rid];
			bool acc <- has_boat ? rc.boat_access_open : rc.road_access_open;
			if (acc and rc.remaining_capacity() >= h.household_size) {
				valid << rc;
			}
		}
		if (empty(valid)) { return nil; }
		valid <- valid sort_by (round((location distance_to each.access_point) * 100.0) * 100.0 + float(each.rc_id));
		return valid[0];
	}

	// Xac minh hien truong KHOP 100% src/event_rules.py (assess_site) + field_discovery cho nhu cau bac cao hon
	action arrive_and_assess_site {
		mission m <- current_mission;
		if (m = nil) { do release_current_mission; return; }
		// Failure on the final street is not a visit or an on-site assessment.
		if (m.target_type = "household" and m.meeting_node < 0) {
			household dest <- hh_by_id[m.target_id];
			if (has_boat ? !dest.home_road.boat_navigable : dest.home_road.is_cut) {
				int rid <- dest.home_road_id;
				ask world { do add_known_cut_road_global(rid); }
				m.status <- dest.home_road.boat_navigable ? "open" : "unreachable";
				m.failed_revision <- access_revision;
				m.assigned_team_id <- "";
				m.assigned_team_type <- "";
				do release_current_mission;
				return;
			}
		}
		// Một nhiệm vụ có thể phải quay lại hoặc đổi đội. Thời gian phản hồi
		// dùng lần đầu, thời gian xác minh tại chỗ dùng lần đến gần nhất.
		m.last_arrived_min <- current_minute;
		if (m.arrived_min < 0) {
			m.arrived_min <- current_minute;
			m.first_arrival_team_id <- team_id;
			m.first_arrival_site <- (m.target_type = "road") ? "road" : (m.meeting_node >= 0 ? "junction" : "home");
			if (m.target_type = "road") {
				m.first_road_end <- (current_node = road_by_target_id[m.target_id].u_node) ? "u" : "v";
			}
		}
		// Ghi nhan doi hien truong da toi xac minh muc tieu ho dan tai thoi diem & muc nuoc hien tai
		if (m.target_type = "household" and (hh_by_id contains_key m.target_id)) {
			household vh <- hh_by_id[m.target_id];
			if ((!vh.away_from_home and m.meeting_node < 0) or (vh.away_from_home and vh.current_node = m.meeting_node)) {
				vh.last_team_verified_min <- current_minute;
				vh.last_verified_water_level <- current_water_level_m;
			}
		}

		// Tap nhu cau thuc su dang ton tai TAI DUNG target_id (khong doc nhan that cua bao cao)
		list<env_incident> local_needs <- [];
		if (incs_by_target contains_key m.target_id) {
			local_needs <- (incs_by_target[m.target_id] where (each.active_now and !each.resolved));
			if (m.target_type = "household") {
				household onsite <- hh_by_id[m.target_id];
				bool present <- onsite.away_from_home ? (onsite.current_node = m.meeting_node) : (m.meeting_node < 0);
				if (!present or onsite.is_moving_evac or onsite.sheltered or onsite.in_transport) {
					local_needs <- [];
				} else if (onsite.safe_upstairs()) {
					local_needs <- local_needs where (each.service_type != "help_shelter");
				}
			}
		}

		// Ghi nhan da tiep can cho cac su co dang mo tai target_id
		loop inc over: local_needs {
			if (!inc.detected) {
				inc.detected <- true;
				inc.detected_min <- current_minute;
				inc.detection_source <- "field_discovery";
			}
			if (!inc.reached) { inc.reached <- true; inc.reached_min <- current_minute; }
		}

		// 1. Khong con nhu cau tai target_id -> stale (neu da xac nhan) hoac verify_empty (6 phut)
		if (empty(local_needs)) {
			bool confirmed_res <- false;
			if (m.target_type = "household" and (hh_by_id contains_key m.target_id)) {
				household seen_h <- hh_by_id[m.target_id];
				confirmed_res <- seen_h.sheltered or seen_h.in_transport or (m.requested_service = "help_shelter" and seen_h.safe_upstairs());
			} else if (m.target_type = "road" and (road_by_target_id contains_key m.target_id)) {
				confirmed_res <- road_by_target_id[m.target_id].is_closed_by_team;
			}
			if (!confirmed_res) {
				confirmed_res <- (mission count (each.target_id = m.target_id and each.served_service = m.requested_service and each.status = "completed") > 0);
			}

			if (confirmed_res) {
				m.site_action <- "stale";
				m.status <- "stale";
				m.completed_min <- current_minute;
				do release_current_mission;
			} else {
				m.site_action <- "verify_empty";
				m.status <- "handling";
				state <- "verifying";
				work_remaining_min <- FALSE_ALARM_VERIFY_MIN;
				pack_assist_budget_min <- 0.0;
			}
			return;
		}

		// 2. Chon dung 1 nhu cau theo thu tu assess_site: (service != requested, -true_priority, inc_id)
		list<env_incident> ordered <- local_needs sort_by ((each.service_type != m.requested_service ? "1_" : "0_") + string(9 - each.true_priority) + "_" + each.inc_id);
		env_incident task <- ordered[0];

		// Bao ca khan cap thu hai ngay ca khi doi phai giao lai viec dang xet.
		// Tiep te y te va cuu ho co the cung bac 3 tai mot ho.
		loop other over: local_needs {
			if (other != task and (other.true_priority > task.true_priority or other.true_priority = 3)) {
				ask world {
					do create_or_update_mission(other.target_id, other.target_type, other.subzone, m.target_loc, "field_discovery", other.service_type, other.true_priority, -1.0, "", false, m.meeting_node);
				}
			}
		}

		// 3. Kiem tra nang luc cho (task.service_type, task.true_priority)
		if (!has_capability_for(task.service_type, task.true_priority, m.target_id)) {
			m.site_action <- "reassign";
			// Neu chinh la ca help_shelter ma doi xuong cung khong co duong toi diem tru -> unreachable
			if (has_boat and task.service_type = "help_shelter") {
				m.requires_boat <- true;
				m.status <- "unreachable";
				m.failed_revision <- access_revision;
			} else {
				m.status <- "reassigned";
				m.completed_min <- current_minute;
				bool req_off <- (team_type = "contributor") or (task.service_type = "deliver_supply" and task.true_priority >= 3) or (task.service_type = "help_shelter");
				// A land team has checked the route to shelter and cannot
				// transport this family. Do not send another land team in a loop.
				bool by_water <- (team_type = "official" and task.service_type = "help_shelter");
				ask world {
					do create_or_update_mission(task.target_id, task.target_type, task.subzone, m.target_loc, "field_discovery", task.service_type, task.true_priority, -1.0, "", req_off, m.meeting_node, by_water);
				}
			}
			do release_current_mission;
			return;
		}

		// 4. Du nang luc: serve (x1.0) hoac switch (x1.5)
		active_task <- task;
		float mult <- 1.0;
		if (task.service_type != m.requested_service) {
			m.site_action <- "switch";
			mult <- MISCLASSIFIED_TIME_MULT;
		} else {
			m.site_action <- "serve";
		}
		float base_d <- world.base_task_duration_min(task.service_type, task.true_priority);
		work_remaining_min <- base_d * mult;
		// Loai phan tang them do doi nhiem vu va thoi gian xac minh khoi ngan sach ho tro ke do!
		pack_assist_budget_min <- (task.service_type = "deliver_supply" and task.true_priority = 2) ? base_d : 0.0;
		m.status <- "handling";
		state <- "handling";
	}

	action complete_active_mission {
		mission m <- current_mission;
		env_incident task <- active_task;
		if (m != nil and task != nil and !task.resolved) {
			task.resolved <- true;
			task.resolved_min <- current_minute;
			m.status <- "completed";
			m.completed_min <- current_minute;
			m.served_service <- task.service_type;
			m.served_tier <- task.true_priority;
			if (task.service_type = "deliver_supply" and m.meeting_node < 0) {
				m.verified_depth <- hh_by_id[task.target_id].current_depth;
			}
			confirmed_service[task.target_id + "/" + task.service_type] <- m;
			m.served_incident_id <- task.inc_id;
			services_completed <- services_completed + 1;
		} else if (m != nil) {
			m.status <- "stale";
			m.completed_min <- current_minute;
		}
		do release_current_mission;
	}

	// Đội chỉ nhận lời nhờ vừa nghe trực tiếp, sau khi Matchmaker đã giao việc.
	// Không tạo nhãn ML, nhiệm vụ tiếp tế hay sự cố mới trong dữ liệu Pha 2.
	action accept_local_request {
		if (has_boat or state != "patrolling" or empty(local_requests)) { return; }
		bool at_alert <- alert_contact_id != "";
		list<household> candidates <- local_requests where (each.requests_local_help(at_alert)
			and !(each.home_road_id in matchmaker_known_cut_roads)
			and known_open_node_comp[each.home_node] = known_open_node_comp[current_node]);
		if (empty(candidates)) { return; }
		household h <- first(candidates sort_by (each.home_loc distance_to location));
		if (team_type = "contributor" and world.det_u01(h.hh_seq, team_seq, 1701 + current_minute) >= p_accept_service) { return; }
		do plan_route_to_node(h.home_node);
		if (current_node != h.home_node and empty(route_edges)) { return; }
		local_home <- h;
		h.local_team_id <- team_id;
		h.local_help_source <- at_alert ? "inform_alert" : "patrol";
		h.local_alert_mission <- alert_contact_id;
		h.local_dispatch_min <- current_minute;
		state <- "local_packing";
	}

	action step_local_packing {
		household h <- local_home;
		if (h.local_arrival_min < 0) {
			if (current_node != goal_node) {
				if (!advance_along_route(base_move_speed, false)) { do release_current_mission; return; }
				if (current_node != goal_node) { return; }
			}
			if (h.home_road.is_cut) {
				ask world { do add_known_cut_road_global(h.home_road_id); }
				do release_current_mission;
				return;
			}
			h.local_arrival_min <- current_minute;
		}
		// Xác minh ở nhà. Không cộng thời gian đi, chờ phản ứng hay làm trùng.
		if (!h.can_prepare_at_home() or h.home_road.is_cut or h.assisted_packing_min >= DUR_DELIVER_SUPPLY
			or h.packing_team_task != nil) {
			do release_current_mission;
			return;
		}
		if (h.local_arrival_min = current_minute or h.reacted_min < 0) { return; }
		h.local_help_this_step <- true;
	}

	action step_responder {
		local_requests <- [];
		alert_contact_id <- "";
		if (state = "local_packing") { do step_local_packing; return; }
		// 1. Dang xac minh bao gia (6 phut)
		if (state = "verifying") {
			work_remaining_min <- work_remaining_min - STEP_MINUTES;
			if (work_remaining_min <= 0.0) {
				if (current_mission != nil) {
					current_mission.status <- "false_alarm";
					current_mission.completed_min <- current_minute;
				}
				do release_current_mission;
			}
			return;
		}

		// 2. Dang xu ly tac vu tai hien truong
		if (state = "handling") {
			// Neu ca da duoc giai quyet boi noi khac (ho da tu so tan) -> dung som
			if (active_task = nil or active_task.resolved or !active_task.active_now
				or (active_task.target_type = "household" and (hh_by_id[active_task.target_id].sheltered
					or hh_by_id[active_task.target_id].in_transport or (hh_by_id[active_task.target_id].away_from_home and hh_by_id[active_task.target_id].current_node != current_mission.meeting_node)))) {
				if (current_mission != nil) {
					current_mission.status <- "stale";
					current_mission.completed_min <- current_minute;
				}
				do release_current_mission;
				return;
			}

			// Ho tro ke do truc tiep (+0.5 diem %/phut) trong dung thoi gian goc deliver_supply bac 2
			if (pack_assist_budget_min > 0.0 and active_task.target_type = "household") {
				household pack_h <- hh_by_id[active_task.target_id];
				if (pack_h.packing_team_task = nil and pack_h.assisted_packing_min < DUR_DELIVER_SUPPLY) {
					pack_h.packing_team_task <- active_task;
				}
				pack_assist_budget_min <- max(0.0, pack_assist_budget_min - STEP_MINUTES);
			}

			work_remaining_min <- work_remaining_min - STEP_MINUTES;
			if (work_remaining_min <= 0.0) {
				string svc <- active_task.service_type;
				if (svc = "help_shelter" and (hh_by_id contains_key active_task.target_id)) {
					household h <- hh_by_id[active_task.target_id];
					// Safe ascent takes priority whenever the refuge remains usable.
					if (!h.away_from_home and h.upper_safe_now) {
						h.reached_upper_refuge <- true;
						h.rescued_safely <- true;
						do complete_active_mission;
					} else {
						bool can_depart <- h.away_from_home or (has_boat ? h.home_road.boat_navigable : !h.home_road.is_cut);
						rescue_center rc <- can_depart ? pick_drop_shelter_for(h) : nil;
						if (rc != nil) {
							escorted_hh <- h;
							drop_rc <- rc;
							h.in_transport <- true;
							h.away_from_home <- true;
							h.is_moving_evac <- false;
							h.evac_blocked <- false;
							current_mission.status <- "transporting";
							state <- "transporting";
							do plan_route_to_node(rc.access_node);
						} else {
							current_mission.requires_boat <- true;
							current_mission.status <- (has_boat or !can_depart) ? "unreachable" : "open";
							current_mission.failed_revision <- access_revision;
							do release_current_mission;
						}
					}
				} else if (svc = "deliver_supply") {
					household h <- hh_by_id[active_task.target_id];
					if (h != nil and !h.aware) { h.aware <- true; h.first_aware_min <- current_minute; }
					do complete_active_mission;
				} else if (svc = "close_road") {
					road_segment rd <- road_by_target_id[active_task.target_id];
					if (rd != nil) {
						rd.is_closed_by_team <- true;
						ask world { do add_known_cut_road_global(rd.road_id); }
						// Phat tin cho ho dan trong ban kinh 120 m
						ask household where ((each.location distance_to rd.shape) <= FIELD_BROADCAST_RADIUS_M) {
							if (!(rd.road_id in known_cut_roads)) {
								known_cut_roads << rd.road_id;
								if (evac_blocked) { blocked_since_min <- -1; }
							}
							if (!aware) { aware <- true; first_aware_min <- current_minute; }
						}
					}
					do complete_active_mission;
				} else {
					// inform_alert: canh bao ho dan trong ban kinh 120 m ve ngap, duong tac va cho tru da biet
					point c_pt <- active_task.target_loc;
					alert_contact_id <- current_mission.m_id;
					ask household where ((each.location distance_to c_pt) <= FIELD_BROADCAST_RADIUS_M) {
						if (!aware) { aware <- true; first_aware_min <- current_minute; }
						if (!evac_warned) {
							evac_warned <- true;
							first_warned_min <- current_minute;
						}
						if (enable_local_packing and requests_local_help(true)) { myself.local_requests << self; }
						if (evac_blocked) { blocked_since_min <- -1; }
						loop kr over: matchmaker_known_cut_roads {
							if (!(kr in known_cut_roads)) { known_cut_roads << kr; }
						}
						loop kf over: matchmaker_known_full_rcs {
							if (!(kf in known_full_rcs)) { known_full_rcs << kf; }
						}
					}
					do complete_active_mission;
				}
			}
			return;
		}

		// 3. Dang van chuyen / diu ho dan toi diem tru (tinh du thoi gian di chuyen + kiem tra suc chua khi den!)
		if (state = "transporting") {
			if (escorted_hh = nil or drop_rc = nil) {
				if (escorted_hh != nil) { escorted_hh.in_transport <- false; }
				do release_current_mission;
				return;
			}
			bool ok <- advance_along_route(base_move_speed, team_type = "contributor");
			escorted_hh.location <- location;
			if (!ok or (route_edge_idx >= length(route_edges) and current_node != drop_rc.access_node)) {
				rescue_center alt <- pick_drop_shelter_for(escorted_hh);
				if (alt != nil) {
					drop_rc <- alt;
					do plan_route_to_node(alt.access_node);
				} else {
					escorted_hh.in_transport <- false;
					escorted_hh.current_node <- current_node;
					escorted_hh.evac_blocked <- true;
					escorted_hh.blocked_since_min <- -1;
					current_mission.meeting_node <- current_node;
					current_mission.target_loc <- road_node_pts[current_node];
					current_mission.status <- "unreachable";
					current_mission.failed_revision <- access_revision;
					do release_current_mission;
				}
				return;
			}
			if (route_edge_idx >= length(route_edges) and current_node = drop_rc.access_node) {
				if (drop_rc.try_admit(escorted_hh.household_size, has_boat)) {
					escorted_hh.in_transport <- false;
					escorted_hh.sheltered <- true;
					escorted_hh.rescued_safely <- true;
					escorted_hh.my_shelter <- drop_rc;
					escorted_hh.location <- drop_rc.location;
					do complete_active_mission;
				} else {
					if (drop_rc.remaining_capacity() < escorted_hh.household_size and !(drop_rc.rc_id in matchmaker_known_full_rcs)) {
						matchmaker_known_full_rcs << drop_rc.rc_id;
					}
					rescue_center alt <- pick_drop_shelter_for(escorted_hh);
					if (alt != nil) {
						drop_rc <- alt;
						do plan_route_to_node(alt.access_node);
					} else {
						escorted_hh.in_transport <- false;
						escorted_hh.current_node <- current_node;
						escorted_hh.evac_blocked <- true;
						escorted_hh.blocked_since_min <- -1;
						current_mission.meeting_node <- current_node;
						current_mission.target_loc <- road_node_pts[current_node];
						current_mission.status <- "unreachable";
						current_mission.failed_revision <- access_revision;
						do release_current_mission;
					}
				}
			}
			return;
		}

		// 4. Dang di chuyen toi hien truong nhiem vu duoc giao
		if (state = "en_route") {
			if (current_mission = nil) { do release_current_mission; return; }
			if (current_node = goal_node) {
				do arrive_and_assess_site;
				return;
			}
			bool ok <- advance_along_route(base_move_speed, false);
			if (!ok or (route_edge_idx >= length(route_edges) and current_node != goal_node)) {
				if (known_graph_dirty) {
					ask world {
						do rebuild_known_open_graph_and_components;
						known_graph_dirty <- false;
					}
				}
				do plan_route_to_node(goal_node);
				if (empty(route_edges) and current_node != goal_node) {
					// Khong the tiep can muc tieu -> tra ve Matchmaker (hoac unreachable neu da la xuong)
					current_mission.assigned_team_id <- "";
					current_mission.assigned_team_type <- "";
					current_mission.status <- has_boat ? "unreachable" : "open";
					current_mission.failed_revision <- access_revision;
					do release_current_mission;
					return;
				}
			}
			if (route_edge_idx >= length(route_edges) and current_node = goal_node) {
				do arrive_and_assess_site;
			}
			return;
		}

		// 5. Dang tuan tra dia ban (patrolling)
		if (empty(route_edges) or route_edge_idx >= length(route_edges)) {
			do pick_next_patrol_goal;
		}
		if (!empty(route_edges)) {
			bool ok <- advance_along_route(patrol_speed, false);
			do scan_along_traversed_segments;
			if (!ok) {
				// Chi chon muc tieu tuan tra moi tranh duong vua bi chan ma khong dung lai as_edge_graph giua buoc
				do pick_next_patrol_goal;
			}
		}
	}
}

species official parent: responder {
	init { team_type <- "official"; }

	aspect default {
		if (has_boat) {
			draw triangle(26) color: rgb(2, 132, 199) border: #black width: 1.4;
		} else {
			draw square(20) color: rgb(29, 78, 216) border: #white width: 1.2;
		}
	}
}

species contributor parent: responder {
	init { team_type <- "contributor"; }

	aspect default {
		draw circle(12) color: rgb(16, 185, 129) border: rgb(6, 78, 59) width: 1.0;
	}
}
