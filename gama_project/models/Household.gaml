/** An toàn của hộ dân, sơ tán, kê đồ và thiệt hại do ngập. */
model Household

import "Environment.gaml"

global {
	// Tốc độ đi bộ
	float HH_WALK_DRY_MPS <- 1.1;
	float HH_WALK_SHALLOW_MPS <- 0.6;
	float HH_VULN_SPEED_FACTOR <- 0.7;

	// Nguong vat ly 2x2 cho help_shelter (khop src/event_rules.py & generate_gama_events.py)
	float HS_NO_REF_OPEN_M <- 0.50;
	float HS_NO_REF_CUT_M <- 0.30;
	float HS_VULN_NO_REF_OPEN_M <- 0.30;
	float HS_VULN_NO_REF_CUT_M <- 0.15;
	float HS_UPPER_CUT_M <- 1.00;
	float HS_VULN_UPPER_OPEN_M <- 0.50;
	float HS_VULN_UPPER_CUT_M <- 0.30;
	float SUPPLY_DEPTH_M <- 0.15;

	// Ke do (Parker 2007) & thiet hai kinh te (QD 425/QD-BXD + QD 409/QD-BXD + JRC 2017, Q4/2025)
	float PARKER_MOVABLE_SHARE <- 0.40;
	float CONTENT_PREP_RATE_PER_MIN <- 0.008; // Giả định thử nghiệm: tự kê 50 phút chạm trần 40%.
	float VOLUNTEER_PREP_BONUS_PER_MIN <- 0.005;
	int LOCAL_PACK_MAX_HH_SIZE <- 2;
	float CONTENT_PREP_MAX_DEPTH_M <- 0.15;
	float JRC_STRUCT_MAX_VND_PER_M2 <- 2450000.0;
	float JRC_CONTENT_MAX_VND_PER_M2 <- 1225000.0;
	list<float> JRC_DEPTHS <- [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0];
	list<float> JRC_FACTORS <- [0.00, 0.33, 0.49, 0.62, 0.72, 0.87, 0.93, 0.98, 1.00];

	// Tra cứu hộ theo mã, vùng và vị trí
	map<string, household> hh_by_id <- [];
	map<string, list<household>> hhs_by_subzone <- [];
	map<string, list<household>> hh_buckets <- [];

	action load_households(string scen_base, int household_limit) {
		csv_file hh_csv <- csv_file(scen_base + "households.csv", ",", true);
		matrix hh_mat <- matrix(hh_csv);
		int hh_limit <- min(household_limit, hh_mat.rows);
		loop r from: 0 to: hh_limit - 1 {
			create household {
				hh_seq <- r + 1;
				hh_id <- string(hh_mat[0, r]);
				household_size <- int(hh_mat[1, r]);
				footprint_id <- int(hh_mat[2, r]);
				bld_id <- int(hh_mat[3, r]);
				subzone <- string(hh_mat[4, r]);
				home_x <- float(hh_mat[5, r]);
				home_y <- float(hh_mat[6, r]);
				home_area_m2 <- float(hh_mat[7, r]);
				asset_area_m2 <- float(hh_mat[8, r]);
				hh_in_footprint <- int(hh_mat[9, r]);
				home_elev_m <- float(hh_mat[10, r]);
				home_wet_lvl <- float(hh_mat[11, r]);
				dem_row <- int(hh_mat[12, r]);
				dem_col <- int(hh_mat[13, r]);
				home_road_id <- int(hh_mat[14, r]);
				has_upper_refuge <- int(hh_mat[15, r]);
				refuge_floor_elev_m <- float(hh_mat[16, r]);
				vulnerable <- int(hh_mat[17, r]);
				non_reacting <- int(hh_mat[18, r]);
				reaction_delay_min <- int(hh_mat[19, r]);
				evac_depth_trigger_m <- float(hh_mat[20, r]);

				home_loc <- world.utm_to_gama(home_x, home_y);
				home_gx <- home_loc.x;
				home_gy <- home_loc.y;
				location <- home_loc;
				my_cell <- dem_cell[dem_col, dem_row];
				home_road <- road_by_id[home_road_id];
				// Gan nut do thi gan nhat cua doan duong tiep can
				point pa <- road_node_pts[home_road.u_node];
				point pb <- road_node_pts[home_road.v_node];
				if ((home_loc distance_to pa) <= (home_loc distance_to pb)) {
					home_node <- home_road.u_node;
				} else {
					home_node <- home_road.v_node;
				}
				home_node_pt <- road_node_pts[home_node];
				v_struct_vnd <- asset_area_m2 * JRC_STRUCT_MAX_VND_PER_M2;
				v_content_vnd <- asset_area_m2 * JRC_CONTENT_MAX_VND_PER_M2;

				hh_by_id[hh_id] <- self;
				if (hhs_by_subzone contains_key subzone) {
					hhs_by_subzone[subzone] << self;
				}
				string hbk <- world.bucket_key(int(floor(home_gx / SPATIAL_BUCKET_M)), int(floor(home_gy / SPATIAL_BUCKET_M)));
				if (!(hh_buckets contains_key hbk)) { hh_buckets[hbk] <- []; }
				hh_buckets[hbk] << self;
			}
		}
	}

	// Noi suy tuyen tinh ham thiet hai JRC 2017 Asia Residential (Bang 3-2)
	float jrc_damage_factor(float depth_m) {
		if (depth_m <= 0.0) { return 0.0; }
		if (depth_m >= 6.0) { return 1.0; }
		loop i from: 0 to: length(JRC_DEPTHS) - 2 {
			float d0 <- JRC_DEPTHS[i];
			float d1 <- JRC_DEPTHS[i + 1];
			if (depth_m >= d0 and depth_m <= d1) {
				float f0 <- JRC_FACTORS[i];
				float f1 <- JRC_FACTORS[i + 1];
				return f0 + (f1 - f0) * (depth_m - d0) / (d1 - d0);
			}
		}
		return 1.0;
	}

	// Bang 2x2 don dieu cho nhu cau help_shelter (khop 100% src/event_rules.py)
	bool needs_help_shelter_rule(bool c_wet, float d_m, bool u_safe, bool r_disc, bool vuln) {
		if (!c_wet) { return false; }
		if (!u_safe) {
			if (!r_disc) {
				return d_m >= (vuln ? HS_VULN_NO_REF_OPEN_M : HS_NO_REF_OPEN_M);
			}
			return d_m >= (vuln ? HS_VULN_NO_REF_CUT_M : HS_NO_REF_CUT_M);
		}
		if (!r_disc) {
			return vuln and (d_m >= HS_VULN_UPPER_OPEN_M);
		}
		return d_m >= (vuln ? HS_VULN_UPPER_CUT_M : HS_UPPER_CUT_M);
	}

	// Cập nhật nhu cầu thực tế của hộ và tình trạng đường tại mỗi bước.
	action update_env_incident_states {
		ask env_incident {
			if (resolved) {
				active_now <- false;
			} else if (target_type = "road") {
				road_segment rd <- road_by_target_id[target_id];
				active_now <- (rd != nil and rd.is_cut and !rd.is_closed_by_team);
			} else {
				household h <- hh_by_id[target_id];
				if (h = nil or h.sheltered or h.in_transport or h.is_moving_evac) {
					active_now <- false;
				} else if (service_type = "help_shelter") {
					active_now <- h.needs_rescue_now();
				} else if (h.away_from_home) {
					active_now <- false;
				} else if (service_type = "deliver_supply") {
					active_now <- (h.current_depth >= SUPPLY_DEPTH_M) or h.true_road_disconn;
				} else {
					active_now <- h.cell_wet and (h.current_depth > 0.0);
				}
			}
			if (active_now and !ever_activated) {
				ever_activated <- true;
				activated_min <- current_minute;
			}
		}
	}
}

// Su co moi truong (chi phia moi truong & xac minh tai hien truong truy cap)
species env_incident {
	string inc_id;
	string target_id;
	string target_type;
	string subzone;
	float target_x;
	float target_y;
	point target_loc;
	int onset_minute;
	int end_minute;
	int pre_existing;
	string service_type;
	int true_priority;
	float peak_depth_m;
	int vulnerable_target;
	int is_critical_road;

	bool active_now <- false;
	bool ever_activated <- false;
	int activated_min <- -1;
	string detection_source <- "";
	float assisted_packing_min <- 0.0;
	bool detected <- false;
	int detected_min <- -1;
	bool reached <- false;
	int reached_min <- -1;
	bool resolved <- false;
	int resolved_min <- -1;
}

// =============================================================================
// Tac tu Ho dan (1.000 ho, 3.656 nguoi; hanh dong cung nhau)
// =============================================================================
species household {
	int hh_seq;
	string hh_id;
	int household_size;
	int footprint_id;
	int bld_id;
	string subzone;
	float home_x;
	float home_y;
	float home_gx;
	float home_gy;
	point home_loc;
	float home_area_m2;
	float asset_area_m2;
	int hh_in_footprint;
	float home_elev_m;
	float home_wet_lvl;
	int dem_row;
	int dem_col;
	int home_road_id;
	int has_upper_refuge;
	float refuge_floor_elev_m;
	int vulnerable;
	int non_reacting;
	int reaction_delay_min;
	float evac_depth_trigger_m;

	dem_cell my_cell;
	road_segment home_road;
	int home_node;
	point home_node_pt;

	// Trang thai vat ly & nhan thuc
	bool cell_wet <- false;
	float current_depth <- 0.0;
	float max_depth <- 0.0;
	bool upper_safe_now <- false;
	bool reached_upper_refuge <- false;
	bool initial_upper <- false;
	string initial_status <- "";
	bool away_from_home <- false;
	bool true_road_disconn <- false;
	bool aware <- false;
	int first_aware_min <- -1;
	bool evac_warned <- false;
	int first_warned_min <- -1;
	int reaction_start_min <- -1;
	int reacted_min <- -1;
	int first_packing_min <- -1;

	// Ke do & thiet hai luy ke JRC/BXD (Q4/2025)
	float v_struct_vnd <- 0.0;
	float v_content_vnd <- 0.0;
	float saved_content_ratio <- 0.0;
	float packing_min <- 0.0;
	float assisted_packing_min <- 0.0;
	env_incident packing_team_task <- nil;
	// Nhờ trực tiếp khi gặp đội. Không phát tin ML hay đóng ca tiếp tế của hộ.
	string local_help_source <- "";
	string local_alert_mission <- "";
	string local_team_id <- "";
	int local_dispatch_min <- -1;
	int local_arrival_min <- -1;
	int local_end_min <- -1;
	float local_assisted_min <- 0.0;
	bool local_help_this_step <- false;
	float prev_f <- 0.0;
	float struct_damage_vnd <- 0.0;
	float content_damage_vnd <- 0.0;
	float content_saved_vnd <- 0.0;
	float initial_struct_damage_vnd <- 0.0;
	float initial_content_damage_vnd <- 0.0;

	// Di chuyen tu so tan & 4 trang thai an toan loai tru nhau
	bool sheltered <- false;
	rescue_center my_shelter <- nil;
	bool in_transport <- false;
	bool is_moving_evac <- false;
	bool evac_blocked <- false;
	int blocked_since_min <- -1;
	int replan_count <- 0;
	bool ever_needed_rescue <- false;
	bool rescued_safely <- false;
	string safety_status <- "safe_at_home"; // sheltered, safe_at_home, pending, stranded_danger
	float my_danger_person_minutes <- 0.0;

	// Thong tin cuc bo ho tu biet (khong toan tri)
	list<int> known_cut_roads <- [];
	list<int> known_full_rcs <- [];
	int last_team_verified_min <- -999;
	float last_verified_water_level <- -999.0;
	int current_node <- 0;
	rescue_center target_rc <- nil;
	list<road_segment> route_edges <- [];
	list<int> route_next_nodes <- [];
	int route_edge_idx <- 0;
	float edge_progress_m <- 0.0;

	action init_state_at_minute_zero {
		current_node <- home_node;
		cell_wet <- (current_water_level_m > 0.0) and (current_water_level_m >= home_wet_lvl);
		current_depth <- cell_wet ? max(0.0, current_water_level_m - home_elev_m) : 0.0;
		max_depth <- current_depth;
		upper_safe_now <- (has_upper_refuge = 1) and (current_water_level_m < refuge_floor_elev_m);
		true_road_disconn <- !home_road.open_can_reach_any_shelter;

		do update_reaction;
		if (current_depth > 0.0) {
			// Nha da ngap o phut 0: khong cap them thoi gian ke do truoc 05h; neu co tang tru hop le thi ho thuong da len tang tru
			if (upper_safe_now and (vulnerable = 0 or current_depth < HS_VULN_NO_REF_OPEN_M)) {
				reached_upper_refuge <- true;
			}
		}

		// Thiet hai ban dau luc 05h00
		prev_f <- world.jrc_damage_factor(max_depth);
		struct_damage_vnd <- v_struct_vnd * prev_f;
		content_damage_vnd <- v_content_vnd * prev_f;
		content_saved_vnd <- 0.0;
		initial_struct_damage_vnd <- struct_damage_vnd;
		initial_content_damage_vnd <- content_damage_vnd;

		do evaluate_safety_status;
	}

	action update_flood_and_damage_step {
		packing_team_task <- nil;
		local_help_this_step <- false;
		cell_wet <- (current_water_level_m > 0.0) and (current_water_level_m >= home_wet_lvl);
		current_depth <- cell_wet ? max(0.0, current_water_level_m - home_elev_m) : 0.0;
		if (current_depth > max_depth) {
			max_depth <- current_depth;
		}
		bool prev_u_safe <- upper_safe_now;
		upper_safe_now <- (has_upper_refuge = 1) and (current_water_level_m < refuge_floor_elev_m);
		if (prev_u_safe and !upper_safe_now) {
			// Nuoc cham/vuot san tang tru -> mat kha nang tru tang tren ngay trong buoc nay
			reached_upper_refuge <- false;
			rescued_safely <- false;
		}
		true_road_disconn <- !home_road.open_can_reach_any_shelter;

		// Tinh thiet hai luy ke JRC khong hoi to (D_content tang theo max(0, F(t) - F(t-1)) dung s(t-1))
		float curr_f <- world.jrc_damage_factor(max_depth);
		float df <- max(0.0, curr_f - prev_f);
		struct_damage_vnd <- v_struct_vnd * curr_f;
		content_damage_vnd <- content_damage_vnd + v_content_vnd * (1.0 - saved_content_ratio) * df;
		content_saved_vnd <- v_content_vnd * curr_f - content_damage_vnd;
		prev_f <- curr_f;
	}

	// Potential thresholds do not overrule a usable refuge actually reached.
	bool safe_upstairs {
		return !away_from_home and !is_moving_evac and upper_safe_now and reached_upper_refuge;
	}

	bool needs_rescue_now {
		if (sheltered or in_transport or safe_upstairs()) { return false; }
		return world.needs_help_shelter_rule(cell_wet, current_depth, upper_safe_now, true_road_disconn, vulnerable = 1);
	}

	// Biết nguy cơ ngay khi thấy nước. Chỉ bắt đầu đồng hồ một lần, kể cả
	// khi đang đợi sau cảnh báo mà nước vào nhà. Hộ chần chừ đợi thấy nước.
	action update_reaction {
		bool sees_water <- !away_from_home and current_depth > 0.0;
		if (sees_water) {
			if (!aware) { aware <- true; first_aware_min <- current_minute; }
			if (!evac_warned) { evac_warned <- true; first_warned_min <- current_minute; }
		}
		if (reaction_start_min < 0 and (sees_water or (evac_warned and non_reacting = 0))) {
			reaction_start_min <- current_minute;
		}
		if (reacted_min < 0 and reaction_start_min >= 0 and current_minute >= reaction_start_min + reaction_delay_min) {
			reacted_min <- current_minute;
		}
	}

	bool can_prepare_at_home {
		return !away_from_home and !sheltered and !in_transport and !is_moving_evac
			and !safe_upstairs() and !needs_rescue_now() and current_depth <= CONTENT_PREP_MAX_DEPTH_M
			and current_depth < evac_depth_trigger_m and saved_content_ratio < PARKER_MOVABLE_SHARE
			and !(vulnerable = 1 and upper_safe_now and current_depth > 0.0);
	}

	// Hộ có thể nhờ ngay lúc được cảnh báo trực tiếp. Đi tuần chỉ nhận
	// tín hiệu từ hộ đã bắt đầu chuẩn bị. Mỗi hộ tối đa một lượt nhờ tại chỗ.
	bool requests_local_help(bool at_alert) {
		return local_dispatch_min < 0 and assisted_packing_min = 0.0
			and (household_size <= LOCAL_PACK_MAX_HH_SIZE or vulnerable = 1)
			and (reacted_min >= 0 or (at_alert and evac_warned and non_reacting = 0))
			and can_prepare_at_home();
	}

	// Count only useful joint minutes, once per household and step. The final
	// fraction of a step stops exactly at the 40% ceiling.
	action pack_at_home {
		// Chỉ ghi công khoảng (t-3,t] khi hộ đã sẵn sàng ở đầu khoảng.
		if (reacted_min < 0 or reacted_min >= current_minute or !can_prepare_at_home()) { return; }
		if (first_packing_min < 0) { first_packing_min <- current_minute - int(STEP_MINUTES); }
		bool assisted <- packing_team_task != nil or local_help_this_step;
		float rate <- CONTENT_PREP_RATE_PER_MIN + (assisted ? VOLUNTEER_PREP_BONUS_PER_MIN : 0.0);
		float dt <- min(STEP_MINUTES, (PARKER_MOVABLE_SHARE - saved_content_ratio) / rate);
		saved_content_ratio <- min(PARKER_MOVABLE_SHARE, saved_content_ratio + dt * rate);
		packing_min <- packing_min + dt;
		if (assisted) {
			assisted_packing_min <- assisted_packing_min + dt;
			if (packing_team_task != nil) {
				packing_team_task.assisted_packing_min <- packing_team_task.assisted_packing_min + dt;
			} else {
				local_assisted_min <- local_assisted_min + dt;
			}
		}
	}

	bool has_open_escape_to_any_rc_with_cap {
		if (!away_from_home and home_road.is_cut) { return false; }
		int c <- open_node_comp[current_node];
		if (c < 0 or !(open_comp_rc_ids contains_key c)) { return false; }
		loop rid over: open_comp_rc_ids[c] {
			rescue_center rc <- rc_by_id[rid];
			if (rc.road_access_open and rc.remaining_capacity() >= household_size) {
				return true;
			}
		}
		return false;
	}

	// Test all destinations in distance order using only household knowledge.
	action choose_evac_route {
		bool was_blocked <- evac_blocked;
		is_moving_evac <- false;
		evac_blocked <- true;
		if (!away_from_home and home_road.is_cut) {
			if (!(home_road_id in known_cut_roads)) { known_cut_roads << home_road_id; }
		} else {
			list<rescue_center> cands <- (rescue_center where (!(each.rc_id in known_full_rcs) and !(each.access_road_id in known_cut_roads))) sort_by (round((location distance_to each.access_point) * 100.0) * 100.0 + float(each.rc_id));
			loop rc over: cands {
				do plan_evac_route_to(rc);
				if (!empty(route_edges) or current_node = rc.access_node) {
					is_moving_evac <- true;
					evac_blocked <- false;
					break;
				}
			}
		}
		if (evac_blocked) {
			target_rc <- nil;
			blocked_since_min <- current_minute;
		} else {
			if (was_blocked) { replan_count <- replan_count + 1; }
			blocked_since_min <- -1;
		}
	}

	action plan_evac_route_to(rescue_center rc) {
		target_rc <- rc;
		route_edges <- [];
		route_next_nodes <- [];
		route_edge_idx <- 0;
		edge_progress_m <- 0.0;
		if (rc = nil) { return; }
		if (current_node = rc.access_node) { return; }

		// Tinh tuyen tranh CHI cac doan ma HO DA BIET BI CAT (khong toan tri)
		if (empty(known_cut_roads)) {
			path p <- path_between(full_road_graph, road_node_pts[current_node], rc.access_point);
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
		} else {
			// BFS nhanh tren node_adj_road_ids bo qua known_cut_roads (tranh goi as_edge_graph ton kem cho tung ho!)
			map<int, int> prev_node <- [];
			map<int, road_segment> prev_road <- [];
			list<int> q <- [current_node];
			prev_node[current_node] <- -1;
			int qi <- 0;
			bool found <- false;
			int goal_n <- rc.access_node;
			loop while: (qi < length(q) and !found) {
				int u <- q[qi];
				qi <- qi + 1;
				loop rid over: node_adj_road_ids[u] {
					if (!(rid in known_cut_roads)) {
						road_segment rd <- road_by_id[rid];
						int v <- (rd.u_node = u) ? rd.v_node : rd.u_node;
						if (!(prev_node contains_key v)) {
							prev_node[v] <- u;
							prev_road[v] <- rd;
							if (v = goal_n) {
								found <- true;
								break;
							}
							q << v;
						}
					}
				}
			}
			if (found) {
				list<road_segment> rev_e <- [];
				list<int> rev_n <- [];
				int cur <- goal_n;
				loop while: (cur != current_node) {
					rev_e << prev_road[cur];
					rev_n << cur;
					cur <- prev_node[cur];
				}
				int n_e <- length(rev_e);
				if (n_e > 0) {
					loop k from: 0 to: n_e - 1 {
						route_edges << rev_e[n_e - 1 - k];
						route_next_nodes << rev_n[n_e - 1 - k];
					}
				}
			}
		}
	}

	action step_household_behavior {
		if (sheltered or in_transport) { return; }

		do update_reaction;

		// Neu dang di bo so tan
		if (is_moving_evac) {
			do advance_evac_walk;
			return;
		}

		if (!away_from_home) {
			if (safe_upstairs()) { evac_blocked <- false; return; }
			do pack_at_home;
			if (upper_safe_now and current_depth > 0.0) {
				if ((vulnerable = 0 and (current_depth > CONTENT_PREP_MAX_DEPTH_M or saved_content_ratio >= PARKER_MOVABLE_SHARE))
					or (vulnerable = 1 and current_depth < HS_VULN_NO_REF_OPEN_M)) {
					reached_upper_refuge <- true;
					evac_blocked <- false;
					return;
				}
			}
			if (upper_safe_now and !needs_rescue_now()) { return; }
			if (current_depth < evac_depth_trigger_m and !(saved_content_ratio >= PARKER_MOVABLE_SHARE and current_depth > 0.0)) {
				evac_blocked <- false;
				return;
			}
		}
		if (vulnerable = 1 and needs_rescue_now()) { return; }

		// New observations after a blockage are local. A reopened edge next to
		// the household is sufficient to retry, without revealing the whole map.
		if (evac_blocked) {
			list<int> nearby <- copy(node_adj_road_ids[current_node]);
			if (!away_from_home and !(home_road_id in nearby)) { nearby << home_road_id; }
			bool retry <- false;
			loop rid over: nearby {
				if (rid in known_cut_roads and !road_by_id[rid].is_cut) {
					remove rid from: known_cut_roads;
					retry <- true;
				}
			}
			if (!retry and blocked_since_min >= 0) { return; }
		}
		do choose_evac_route;
		if (is_moving_evac) { do advance_evac_walk; }
	}

	action advance_evac_walk {
		if (target_rc = nil) {
			is_moving_evac <- false;
			evac_blocked <- true;
			return;
		}
		float rem_sec <- STEP_SECONDS;
		bool blocked_now <- false;
		loop while: (rem_sec > 0.0 and route_edge_idx < length(route_edges)) {
			road_segment rd <- route_edges[route_edge_idx];
			if (rd.is_cut) {
				// Moi truong chan di qua doan duong thuc su bi cat -> cap nhat tri thuc cuc bo & tim duong khac
				if (!(rd.road_id in known_cut_roads)) { known_cut_roads << rd.road_id; }
				blocked_now <- true;
				break;
			}
			float base_spd <- (rd.road_depth_m > ROAD_SHALLOW_DEPTH_M) ? HH_WALK_SHALLOW_MPS : HH_WALK_DRY_MPS;
			float eff_spd <- base_spd * ((vulnerable = 1) ? HH_VULN_SPEED_FACTOR : 1.0);
			float seg_len <- max(1.0, rd.length_m);
			float dist_left <- max(0.0, seg_len - edge_progress_m);
			float can_go <- eff_spd * rem_sec;
			away_from_home <- true;
			if (can_go >= dist_left) {
				rem_sec <- rem_sec - (dist_left / eff_spd);
				current_node <- route_next_nodes[route_edge_idx];
				location <- road_node_pts[current_node];
				route_edge_idx <- route_edge_idx + 1;
				edge_progress_m <- 0.0;
			} else {
				edge_progress_m <- edge_progress_m + can_go;
				float ratio <- min(1.0, edge_progress_m / seg_len);
				point p_from <- road_node_pts[(route_next_nodes[route_edge_idx] = rd.v_node) ? rd.u_node : rd.v_node];
				point p_to <- road_node_pts[route_next_nodes[route_edge_idx]];
				location <- {p_from.x + (p_to.x - p_from.x) * ratio, p_from.y + (p_to.y - p_from.y) * ratio};
				rem_sec <- 0.0;
			}
		}

		if (blocked_now) {
			// The last reachable junction is the waiting point in this network model.
			if (away_from_home) { location <- road_node_pts[current_node]; }
			do choose_evac_route;
			return;
		}

		// Den diem tru: kiem tra suc chua thuc te & cua vao
		if (route_edge_idx >= length(route_edges) and current_node = target_rc.access_node) {
			if (target_rc.try_admit(household_size, false)) {
				sheltered <- true;
				my_shelter <- target_rc;
				is_moving_evac <- false;
				evac_blocked <- false;
				away_from_home <- true;
				location <- target_rc.location;
			} else {
				// Thieu cho (VD ho 4 nguoi gap diem con 3 cho) hoac duong vao bi cat -> doi diem khac
				if (!target_rc.road_access_open) {
					if (!(target_rc.access_road_id in known_cut_roads)) { known_cut_roads << target_rc.access_road_id; }
				} else if (!(target_rc.rc_id in known_full_rcs)) {
					known_full_rcs << target_rc.rc_id;
				}
				do choose_evac_route;
			}
		}
	}

	action evaluate_safety_status {
		if (sheltered) {
			safety_status <- "sheltered";
			return;
		}
		if (in_transport) {
			// Dang duoc doi cuu ho van chuyen an toan toi diem tru: chua tinh sheltered, khong cong nguoi-phut nguy hiem
			safety_status <- "pending";
			return;
		}
		if (!away_from_home and !is_moving_evac and (current_depth <= 0.0 or safe_upstairs())) {
			safety_status <- "safe_at_home";
			return;
		}
		bool need_hs <- needs_rescue_now();
		bool can_self_escape <- has_open_escape_to_any_rc_with_cap() and !(vulnerable = 1 and need_hs);
		if (need_hs and !can_self_escape) {
			safety_status <- "stranded_danger";
			ever_needed_rescue <- true;
		} else {
			safety_status <- "pending";
		}
	}

	aspect default {
		if (!light_display_mode) {
			rgb col <- rgb(16, 185, 129);
			if (safety_status = "stranded_danger") { col <- rgb(220, 38, 38); }
			else if (safety_status = "pending") { col <- rgb(245, 158, 11); }
			else if (safety_status = "sheltered") { col <- rgb(37, 99, 235); }
			draw circle(vulnerable = 1 ? 11 : 6) color: col border: (vulnerable = 1 ? #black : col);
		}
	}
}
