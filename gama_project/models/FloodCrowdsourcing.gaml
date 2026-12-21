/**
 * Name: FloodCrowdsourcing
 * Description: Mo hinh da tac tu GAMA cho quan ly lu lut ket hop du lieu cong dong tai TP. Hue (Pha 3, V2.1).
 *              Ho tro 3 che do doi chung (case1_official_only, with_cs_ml, with_cs_oracle) tren cung
 *              nguon luc, dia hinh FABDEM V1-2 25m, mang duong bo 1.806 doan, 6 diem tru va 1.000 ho (3.656 nguoi).
 *              Bao gom Run_GUI (che do day du va che do nhe) va Headless_Eval (khong xuat anh).
 */
model FloodCrowdsourcing

// Các tệp dùng chung một mô hình. Mỗi tệp nạp tệp kế tiếp trong chuỗi dưới đây.
// Metrics.gaml -> Rescue.gaml -> Household.gaml -> Environment.gaml
import "Metrics.gaml"

global {
	// Kịch bản, dân cư và đầu ra
	string flood_scenario <- "oct2025" among: ["oct2025", "nov2023"];
	string delay_profile <- "base" among: ["fast", "base", "slow"];
	string scenario_dir <- "";
	bool enable_crowd_channel <- true; // Tat kenh cong dong o TH2 de doi chung khop TH1
	string crowd_events_override <- ""; // Tuy chon duong dan tuong doi trong includes/ cho kiem thu bien

	int nb_households <- 1000;
	int nb_officials <- 40;
	int nb_official_boats <- 16;
	int nb_contributors <- 60;

	string run_id <- "";
	string output_dir <- "";
	bool write_logs <- true;
	int max_cycles <- 300; // 300 buoc x 3 phut = 900 phut (301 moc ghi 0..300)

	string resolved_scenario <- "";
	string resolved_run_id <- "";
	bool crowd_active <- false;
	float wall_start_ms <- 0.0;
	float wall_elapsed_s <- 0.0;

	// Kênh chính thức và điều kiện phát tin cộng đồng
	map<string, float> BULLETIN_REACH_PROB <- [
		"kttv_hue_s"::0.35,
		"pctt_official"::0.35,
		"hue_s_loudspeaker"::0.45,
		"local_authority"::0.40,
		"market_management"::0.45
	];
	map<string, string> env_report_links <- []; // CHI MOI TRUONG DOC (report_links.csv)
	int reports_emitted_obs <- 0;
	int reports_suppressed_obs <- 0;
	int reports_received <- 0;
	int reports_after_window <- 0;

	string build_scenario_name(string fl, int sd, float off_m, string dprof) {
		int cm <- int(round(off_m * 100.0));
		string sgn <- (cm < 0) ? "m" : "p";
		int acm <- abs(cm);
		string cm_str <- (acm < 10) ? ("0" + string(acm)) : string(acm);
		return fl + "_s" + string(sd) + "_off" + sgn + cm_str + "_" + dprof;
	}

	// =========================================================================
	// Khoi tao mo phong (cycle = 0, phut 0)
	// =========================================================================
	init {
		wall_start_ms <- gama.machine_time;
		resolved_scenario <- (scenario_dir != "") ? scenario_dir : build_scenario_name(flood_scenario, sim_seed, water_level_offset_m, delay_profile);
		crowd_active <- (sim_mode != "case1_official_only") and enable_crowd_channel;
		resolved_run_id <- (run_id != "") ? run_id : (resolved_scenario + "_" + sim_mode + (crowd_active ? "" : (sim_mode = "case1_official_only" ? "" : "_nocrowd")));
		resolved_output_dir <- (output_dir != "") ? output_dir : ("../../results/sim_logs/" + resolved_run_id);

		loop sz over: SUBZONES {
			roads_by_subzone[sz] <- [];
			hhs_by_subzone[sz] <- [];
		}

		string scen_base <- "../includes/" + resolved_scenario + "/";
		do load_gis;
		do load_flood_and_bulletins;
		do load_households(scen_base, nb_households);
		total_people <- household sum_of each.household_size;
		do load_incidents(scen_base);
		if (crowd_active) { do load_crowd_reports(scen_base); }

		// Cap nhat vat ly moc 0 (05h00) truoc khi dat luc luong & tinh thiet hai dau ky
		sim_step_no <- 0;
		current_minute <- 0;
		do update_physical_flood_and_graphs;
		do rebuild_known_open_graph_and_components;
		known_graph_dirty <- false;
		do create_response_teams;

		// Xu ly ban tin chinh thuc truoc 05h va trang thai dau ky tai phut 0
		do process_official_bulletins;
		ask household {
			do init_state_at_minute_zero;
			initial_status <- safety_status;
			initial_upper <- reached_upper_refuge;
		}
		do update_env_incident_states;
		// Khong phat tin truoc 05h, nhung tin co observed_minute = 0 duoc kiem tra o moc 0
		if (crowd_active) {
			do process_crowd_observation_and_receipt;
		}
		do dispatch_at_boundary;
		do compute_and_record_metrics;

		float max_hh_cell_err <- max(household collect (each.home_loc distance_to each.my_cell.location));
		write "[FLOOD_SIM] Khoi tao xong " + resolved_run_id
			+ " | mode=" + sim_mode + " | crowd_active=" + crowd_active
			+ " | H0=" + fmt_f(current_water_level_m, 3) + "m"
			+ " | hh=" + length(household) + " (" + total_people + " nguoi, max_cell_err=" + fmt_f(max_hh_cell_err, 2) + "m)"
			+ " | off=" + length(official) + " (xuong=" + (official count each.has_boat) + ")"
			+ " | con=" + length(contributor);
	}

	// =========================================================================
	// Vong lap chinh tung buoc 3 phut (sim_step_no = 1..300 => phut 3..900)
	// =========================================================================
	// Kết thúc di chuyển và xử lý trong (t-3,t] trước khi giao việc cho khoảng (t,t+3].
	action dispatch_at_boundary {
		if (known_graph_dirty) {
			do rebuild_known_open_graph_and_components;
			known_graph_dirty <- false;
		}
		// Kết thúc ngay tại mốc đủ 12 phút cùng làm, đạt trần hoặc phải trú/sơ tán.
		list<responder> teams <- list(contributor) + list(official);
		do reconcile_confirmed_work(teams);
		ask teams where (each.local_home != nil and each.local_home.local_arrival_min >= 0) {
			if (local_home.assisted_packing_min >= DUR_DELIVER_SUPPLY or !local_home.can_prepare_at_home()) {
				do release_current_mission;
			}
		}
		if (sim_step_no < max_cycles) {
			do run_matchmaker_dispatch;
			ask teams where (!empty(each.local_requests)) { do accept_local_request; }
		}
	}

	reflex main_simulation_step when: (sim_step_no < max_cycles) {
		// 1. Tich luy nguoi-phut nguy hiem o dau khoang [sim_step_no -> sim_step_no+1] (300 khoang: 0..299)
		danger_person_minutes <- danger_person_minutes + STEP_MINUTES * float(stranded_danger_people);
		ask household where (each.safety_status = "stranded_danger") {
			my_danger_person_minutes <- my_danger_person_minutes + STEP_MINUTES * float(household_size);
		}

		// 2. Tien dong ho sang moc tiep theo va cap nhat vat ly ngap & do thi
		sim_step_no <- sim_step_no + 1;
		current_minute <- sim_step_no * int(STEP_MINUTES);
		do update_physical_flood_and_graphs;

		// 3. Cập nhật ngập, thiệt hại lũy kế và nhu cầu tại hiện trường.
		ask household {
			do update_flood_and_damage_step;
		}
		do update_env_incident_states;

		// 4. Nhận bản tin và xử lý các tin cộng đồng đã đến hạn.
		do process_official_bulletins;
		if (crowd_active) {
			do process_crowd_observation_and_receipt;
		}

		// 5. Các đội thực hiện nhiệm vụ đã nhận hoặc tuần tra trong khoảng vừa qua.
		do refresh_patrol_coverage;
		stopped_on_route <- household where (each.away_from_home and each.evac_blocked and !each.sheltered and !each.in_transport);
		ask official {
			do step_responder;
		}
		ask contributor {
			do step_responder;
		}

		// 6. Hanh vi ho dan (ke do, len tang tru, tu so tan) & danh gia lai 4 trang thai an toan
		ask household {
			do step_household_behavior;
		}
		do update_env_incident_states;
		ask household {
			do evaluate_safety_status;
		}

		// 7. Điều phối cho khoảng tiếp theo và ghi trạng thái tại mốc hiện tại.
		do dispatch_at_boundary;
		do compute_and_record_metrics;

		// Ghi cả các ca đang chờ khi kết thúc lượt.
		if (sim_step_no = max_cycles) {
			wall_elapsed_s <- (gama.machine_time - wall_start_ms) / 1000.0;
			if (write_logs) {
				do export_all_logs;
			}
			write "[FLOOD_SIM] Hoan thanh " + resolved_run_id
				+ " | phut=" + current_minute
				+ " | danger_pm=" + fmt_f(danger_person_minutes, 1)
				+ " | safe=" + fmt_f(safe_pct, 2) + "% (shelter=" + fmt_f(sheltered_pct, 2) + "%, home=" + fmt_f(safe_at_home_pct, 2) + "%)"
				+ " | econ=" + fmt_f(total_econ_damage_bvnd, 3) + "B (struct=" + fmt_f(struct_damage_bvnd, 3) + "B, mov=" + fmt_f(movable_damage_bvnd, 3) + "B, saved=" + fmt_f(movable_saved_bvnd, 3) + "B)"
				+ " | missions=" + services_created + "/" + services_completed
				+ " | wall=" + fmt_f(wall_elapsed_s, 2) + "s";
		}
	}

	action load_flood_and_bulletins {
		csv_file fc_csv <- csv_file("../includes/flood_curve_" + flood_scenario + ".csv", ",", true);
		matrix fc_mat <- matrix(fc_csv);
		loop r from: 0 to: fc_mat.rows - 1 {
			flood_curve << float(fc_mat[1, r]);
		}

		csv_file bul_csv <- csv_file("../includes/official_bulletins_" + flood_scenario + ".csv", ",", true);
		matrix bul_mat <- matrix(bul_csv);
		loop r from: 0 to: bul_mat.rows - 1 {
			create official_bulletin {
				bul_seq <- r + 1;
				bulletin_id <- string(bul_mat[0, r]);
				issued_min <- int(bul_mat[4, r]);
				subzone <- string(bul_mat[5, r]);
				channel <- string(bul_mat[6, r]);
				msg_text <- string(bul_mat[7, r]);
				delivered <- false;
			}
		}
	}

	action load_incidents(string scen_base) {
		csv_file inc_csv <- csv_file(scen_base + "incidents.csv", ",", true);
		matrix inc_mat <- matrix(inc_csv);
		loop r from: 0 to: inc_mat.rows - 1 {
			create env_incident {
				inc_id <- string(inc_mat[0, r]);
				target_id <- string(inc_mat[1, r]);
				target_type <- string(inc_mat[2, r]);
				subzone <- string(inc_mat[3, r]);
				target_x <- float(inc_mat[4, r]);
				target_y <- float(inc_mat[5, r]);
				onset_minute <- int(inc_mat[6, r]);
				end_minute <- int(inc_mat[7, r]);
				pre_existing <- int(inc_mat[8, r]);
				service_type <- string(inc_mat[9, r]);
				true_priority <- int(inc_mat[10, r]);
				peak_depth_m <- float(inc_mat[11, r]);
				vulnerable_target <- int(inc_mat[12, r]);
				is_critical_road <- int(inc_mat[13, r]);
				target_loc <- world.utm_to_gama(target_x, target_y);

				inc_by_id[inc_id] <- self;
				if (!(incs_by_target contains_key target_id)) {
					incs_by_target[target_id] <- [];
				}
				incs_by_target[target_id] << self;
			}
		}
	}

	action load_crowd_reports(string scen_base) {
		csv_file rl_csv <- csv_file(scen_base + "report_links.csv", ",", true);
		matrix rl_mat <- matrix(rl_csv);
		if (rl_mat.rows > 0) {
			loop r from: 0 to: rl_mat.rows - 1 {
				string rid_s <- string(rl_mat[0, r]);
				string iid_s <- string(rl_mat[1, r]);
				env_report_links[rid_s] <- iid_s;
			}
		}

		string ce_path <- (crowd_events_override != "")
			? ("../includes/" + crowd_events_override)
			: (scen_base + ((sim_mode = "with_cs_oracle") ? "crowd_events_oracle.csv" : "crowd_events_ml.csv"));
		csv_file ce_csv <- csv_file(ce_path, ",", true);
		matrix ce_mat <- matrix(ce_csv);
		if (ce_mat.rows > 0) {
			loop r from: 0 to: ce_mat.rows - 1 {
				create crowd_report {
					report_id <- string(ce_mat[0, r]);
					observed_minute <- int(ce_mat[1, r]);
					received_minute <- int(ce_mat[2, r]);
					service_type <- string(ce_mat[3, r]);
					triage_tier <- int(ce_mat[4, r]);
					confidence <- float(ce_mat[5, r]);
					target_id <- string(ce_mat[6, r]);
					target_x <- float(ce_mat[7, r]);
					target_y <- float(ce_mat[8, r]);
					subzone <- string(ce_mat[9, r]);
					target_loc <- world.utm_to_gama(target_x, target_y);
				}
			}
		}
	}

	// Ty trong dan cu theo thu tu SUBZONES. Chia phan du lon nhat,
	// neu bang nhau uu tien vung dung truoc de giong nhau giua cac TH.
	list<int> contributor_counts(int n_teams) {
		list<int> shares_pct <- [5, 30, 50, 15];
		list<int> quotas <- [];
		list<int> remainders <- [];
		int seats_left <- n_teams;
		loop pct over: shares_pct {
			int scaled_n <- n_teams * pct;
			int floor_n <- int(floor(scaled_n / 100.0));
			quotas << floor_n;
			remainders << (scaled_n mod 100);
			seats_left <- seats_left - floor_n;
		}
		loop while: (seats_left > 0) {
			int winner_z <- 0;
			loop z from: 1 to: (length(remainders) - 1) {
				if (remainders[z] > remainders[winner_z]) { winner_z <- z; }
			}
			quotas[winner_z] <- quotas[winner_z] + 1;
			remainders[winner_z] <- -1;
			seats_left <- seats_left - 1;
		}
		return quotas;
	}

	action create_response_teams {
		// Phan bo dia ban ban dau dong nhat giua TH1, TH2 va Oracle
		list<string> boat_subzones <- [
			"con_hen", "con_hen", "con_hen", "con_hen",
			"dong_ba_gia_hoi", "dong_ba_gia_hoi", "dong_ba_gia_hoi", "dong_ba_gia_hoi", "dong_ba_gia_hoi", "dong_ba_gia_hoi",
			"phu_hoi_vy_da", "phu_hoi_vy_da", "phu_hoi_vy_da", "phu_hoi_vy_da", "phu_hoi_vy_da", "phu_hoi_vy_da"
		];
		list<string> road_off_subzones <- [
			"con_hen", "con_hen",
			"dong_ba_gia_hoi", "dong_ba_gia_hoi", "dong_ba_gia_hoi", "dong_ba_gia_hoi", "dong_ba_gia_hoi", "dong_ba_gia_hoi", "dong_ba_gia_hoi",
			"phu_hoi_vy_da", "phu_hoi_vy_da", "phu_hoi_vy_da", "phu_hoi_vy_da", "phu_hoi_vy_da", "phu_hoi_vy_da", "phu_hoi_vy_da", "phu_hoi_vy_da", "phu_hoi_vy_da", "phu_hoi_vy_da", "phu_hoi_vy_da",
			"citadel_high", "citadel_high", "citadel_high", "citadel_high"
		];

		int actual_boats <- min(nb_official_boats, nb_officials);
		if (nb_officials > 0) {
			loop i from: 1 to: nb_officials {
				bool is_b <- (i <= actual_boats);
				string sz <- is_b
					? boat_subzones[(i - 1) mod length(boat_subzones)]
					: road_off_subzones[(i - actual_boats - 1) mod length(road_off_subzones)];
				list<road_segment> cand_roads <- (roads_by_subzone[sz] where (is_b ? each.boat_navigable : !each.is_cut));
				if (empty(cand_roads)) { cand_roads <- roads_by_subzone[sz]; }
				int r_idx <- int(floor(det_u01(7001, i, 1) * length(cand_roads))) mod length(cand_roads);
				road_segment start_rd <- cand_roads[r_idx];
				create official {
					team_seq <- i;
					team_id <- "OFF_" + world.pad_int(i, 2);
					has_boat <- is_b;
					assigned_subzone <- sz;
					base_move_speed <- OFFICIAL_ROAD_SPEED_MPS;
					patrol_speed <- OFFICIAL_PATROL_SPEED_MPS;
					current_node <- start_rd.u_node;
					location <- road_node_pts[current_node];
				}
			}
		}

		// Giu nguyen thu tu va vi tri khoi tao khi dung 60 TNV (3, 18, 30, 9).
		list<int> zone_counts <- contributor_counts(nb_contributors);
		list<string> contrib_subzones <- [];
		loop z from: 0 to: (length(SUBZONES) - 1) {
			if (zone_counts[z] > 0) {
				loop j from: 1 to: zone_counts[z] { contrib_subzones << SUBZONES[z]; }
			}
		}
		if (nb_contributors > 0) {
			loop i from: 1 to: nb_contributors {
				string sz <- contrib_subzones[i - 1];
				list<road_segment> cand_roads <- (roads_by_subzone[sz] where (!each.is_cut));
				if (empty(cand_roads)) { cand_roads <- roads_by_subzone[sz]; }
				int r_idx <- int(floor(det_u01(8001, i, 1) * length(cand_roads))) mod length(cand_roads);
				road_segment start_rd <- cand_roads[r_idx];
				create contributor {
					team_seq <- i;
					team_id <- "CON_" + world.pad_int(i, 2);
					has_boat <- false;
					assigned_subzone <- sz;
					base_move_speed <- CONTRIB_SPEED_MPS;
					patrol_speed <- CONTRIB_PATROL_SPEED_MPS;
					current_node <- start_rd.u_node;
					location <- road_node_pts[current_node];
				}
			}
		}
		list<int> placed <- [];
		loop zone_name over: SUBZONES {
			placed << (contributor count (each.assigned_subzone = zone_name));
		}
		write "[FLOOD_SIM] Contributors by subzone " + string(placed);
	}

	// =========================================================================
	// Ban tin chinh thuc (dung chung TH1, TH2, Oracle; phan biet truoc 05h 2025 vs 2023)
	// =========================================================================
	action process_official_bulletins {
		loop b over: (official_bulletin where (!each.delivered and current_minute >= each.issued_min)) {
			b.delivered <- true;
			// Phan biet du bao mua dien rong truoc 05h nam 2025 (OCT25_B01) voi canh bao lu cu the
			bool is_wide_rain_forecast <- (b.bulletin_id = "OCT25_B01");
			float p_reach <- (BULLETIN_REACH_PROB contains_key b.channel) ? BULLETIN_REACH_PROB[b.channel] : 0.35;

			list<household> target_hhs <- (b.subzone = "all") ? list(household) : hhs_by_subzone[b.subzone];
			ask target_hhs {
				// Tiep can kenh ban tin tat dinh theo (sim_seed, hh_seq, bul_seq) — dong nhat tuyet doi TH1/TH2/Oracle
				// Ho de ton thuong van co the nhan ban tin canh bao (chi khong tu gui SOS)
				float u_b <- world.det_u01(hh_seq, b.bul_seq, 409);
				if (u_b < p_reach) {
					if (!aware) {
						aware <- true;
						first_aware_min <- current_minute;
					}
					if (!is_wide_rain_forecast and !evac_warned) {
						evac_warned <- true;
						first_warned_min <- current_minute;
					}
				}
			}

			// Dieu phoi tu xa tu nguon chinh thuc & BQL cho (cong bang ca TH1 & TH2 theo Muc 3.2)
			if (b.bulletin_id = "OCT25_B05") {
				// BQL cho Dong Ba bao ngap duong Chuong Duong & van dong di doi hang hoa
				road_segment cd_rd <- road_by_id[638];
				if (cd_rd != nil) {
					do add_known_cut_road_global(638);
					do create_or_update_mission("RD_0638", "road", cd_rd.subzone, cd_rd.location, "official_bulletin", "close_road", 2, -1.0, "");
					// Tao toi da 8 nhiem vu ho tro ke do/tiep te doc Chuong Duong de TNV co the nhan viec tu xa o ca TH1 & TH2
					list<household> near_cd <- (hhs_by_subzone["dong_ba_gia_hoi"] where (!each.sheltered and !each.in_transport and (each.home_loc distance_to cd_rd.shape) <= 150.0)) sort_by each.hh_id;
					int lim <- min(8, length(near_cd));
					if (lim > 0) {
						loop k from: 0 to: lim - 1 {
							household hk <- near_cd[k];
							do create_or_update_mission(hk.hh_id, "household", hk.subzone, hk.home_loc, "official_bulletin", "deliver_supply", 2, -1.0, "");
						}
					}
				}
			} else if (b.bulletin_id = "OCT25_B06") {
				// Chinh quyen dia phuong bao nuoc tai Dap Da / Nguyen Cong Tru
				road_segment dd_rd <- road_by_id[610];
				if (dd_rd != nil) {
					do add_known_cut_road_global(610);
					do create_or_update_mission("RD_0610", "road", dd_rd.subzone, dd_rd.location, "official_bulletin", "close_road", 2, -1.0, "");
				}
				road_segment nct_rd <- road_by_id[595];
				if (nct_rd != nil) {
					list<household> near_nct <- (hhs_by_subzone["phu_hoi_vy_da"] where (!each.sheltered and (each.home_loc distance_to nct_rd.shape) <= 120.0)) sort_by each.hh_id;
					if (!empty(near_nct)) {
						household h0 <- near_nct[0];
						do create_or_update_mission(h0.hh_id, "household", h0.subzone, h0.home_loc, "official_bulletin", "inform_alert", 1, -1.0, "");
					}
				}
			} else if (b.bulletin_id = "NOV23_B01") {
				// Canh bao nuoc tran Dap Da & chuan bi so tan Phu Hoi - Vy Da
				road_segment dd_rd <- road_by_id[610];
				if (dd_rd != nil) {
					do add_known_cut_road_global(610);
					do create_or_update_mission("RD_0610", "road", dd_rd.subzone, dd_rd.location, "official_bulletin", "close_road", 2, -1.0, "");
				}
			} else if (b.bulletin_id = "NOV23_B05") {
				// Chinh quyen bao khu dan cu Phu Hoi ngap sau > 1m
				road_segment nct_rd <- road_by_id[595];
				if (nct_rd != nil) {
					list<household> near_ph <- (hhs_by_subzone["phu_hoi_vy_da"] where (!each.sheltered and !each.in_transport and (each.home_loc distance_to nct_rd.shape) <= 160.0)) sort_by each.hh_id;
					int lim <- min(6, length(near_ph));
					if (lim > 0) {
						loop k from: 0 to: lim - 1 {
							household hk <- near_ph[k];
							do create_or_update_mission(hk.hh_id, "household", hk.subzone, hk.home_loc, "official_bulletin", "deliver_supply", 2, -1.0, "");
						}
					}
				}
			}
		}
	}

	// Kiem tra dung nhu cau goc tai observed_minute (can_emit_at_observation) va chuyen cho Matchmaker tai received_minute
	action process_crowd_observation_and_receipt {
		// 1. Cong quan sat (CHI KIEM TRA 1 LAN tai observed_minute, khong xoa tin tren duong truyen!)
		list<crowd_report> due_obs <- (crowd_report where (!each.obs_checked and current_minute >= each.observed_minute)) sort_by (world.pad_int(each.observed_minute, 5) + "_" + each.report_id);
		loop rep over: due_obs {
			rep.obs_checked <- true;
			string linked_inc <- env_report_links[rep.report_id];
			if (linked_inc = "") {
				// Khoa ca rong = tin nhieu, luon cho phat neu da qua bo loc
				rep.emitted <- true;
				reports_emitted_obs <- reports_emitted_obs + 1;
			} else {
				env_incident orig_inc <- inc_by_id[linked_inc];
				// Reports in the input have a fixed home address. Once sent, a
				// message remains in transit even if the household subsequently leaves.
				if (orig_inc != nil and orig_inc.active_now and !orig_inc.resolved
					and (orig_inc.target_type != "household" or !hh_by_id[orig_inc.target_id].away_from_home)) {
					rep.emitted <- true;
					reports_emitted_obs <- reports_emitted_obs + 1;
				} else {
					rep.emitted <- false;
					rep.suppressed_at_obs <- true;
					reports_suppressed_obs <- reports_suppressed_obs + 1;
				}
			}
		}

		// 2. Cong nhan tai Matchmaker (chi nhan tin <= 900 phut khi current_minute >= received_minute)
		list<crowd_report> due_rx <- (crowd_report where (each.emitted and !each.delivered_to_mm and (current_minute >= each.received_minute or current_minute = SIM_TOTAL_MINUTES))) sort_by (world.pad_int(each.received_minute, 5) + "_" + world.pad_int(each.observed_minute, 5) + "_" + each.report_id);
		loop rep over: due_rx {
			rep.delivered_to_mm <- true;
			if (rep.received_minute > SIM_TOTAL_MINUTES) {
				reports_after_window <- reports_after_window + 1;
			} else {
				reports_received <- reports_received + 1;
				do ingest_crowd_report_in_matchmaker(rep);
			}
		}
	}
}

species official_bulletin {
	int bul_seq;
	string bulletin_id;
	int issued_min;
	string subzone;
	string channel;
	string msg_text;
	bool delivered <- false;
}

// =============================================================================
// Thuc nghiem Run_GUI (co che do nhe) va Headless_Eval (tat xuat anh)
// =============================================================================
experiment Run_GUI title: "Mo phong lu TP. Hue - Pha 3 (GUI)" type: gui {
	parameter "Che do mo phong" var: sim_mode category: "Kich ban";
	parameter "Tran lu" var: flood_scenario category: "Kich ban";
	parameter "Seed" var: sim_seed category: "Kich ban";
	parameter "Do lech muc nuoc (m)" var: water_level_offset_m category: "Kich ban";
	parameter "Ho so do tre tin" var: delay_profile category: "Kich ban";
	parameter "Bat kenh cong dong" var: enable_crowd_channel category: "Kich ban";
	parameter "So TNV (Contributor)" var: nb_contributors category: "Luc luong";
	parameter "Xac suat TNV nhan viec" var: p_accept_service category: "Luc luong";
	parameter "Che do hien thi nhe (an luoi & cham ho)" var: light_display_mode category: "Hien thi";
	parameter "Hien nhan diem tru" var: show_labels category: "Hien thi";
	parameter "Ghi tep log CSV" var: write_logs category: "Dau ra";

	init {
		enable_dem_color <- true;
	}

	output {
		display "Ban do lu TP. Hue (Day du - Java2D)" type: java2D background: rgb(245, 244, 238) antialias: true refresh: every(2 #cycles) {
			grid dem_cell;
			species river_area aspect: default refresh: false;
			species building aspect: default;
			species road_segment aspect: default;
			species household aspect: default;
			species rescue_center aspect: default;
			species official aspect: default;
			species contributor aspect: default;
		}

		display "Ban do lu TP. Hue (Che do nhe - Java2D)" type: java2D background: rgb(245, 244, 238) antialias: true refresh: every(3 #cycles) {
			species river_area aspect: default refresh: false;
			species building aspect: default;
			species road_segment aspect: default;
			species rescue_center aspect: default;
			species official aspect: default;
			species contributor aspect: default;
		}

		display "An toan & Nguoi-phut nguy hiem" type: java2D refresh: every(3 #cycles) {
			chart "Ty le dan cu (%)" type: series {
				data "An toan tong (%)" value: safe_pct color: rgb(22, 163, 74);
				data "Diem tru (%)" value: sheltered_pct color: rgb(37, 99, 235);
				data "Tai nha an toan (%)" value: safe_at_home_pct color: rgb(16, 185, 129);
				data "Co lap nguy hiem (%)" value: stranded_danger_pct color: rgb(220, 38, 38);
				data "Nhan thuc (%)" value: awareness_pct color: rgb(245, 158, 11);
			}
		}

		monitor "Phut" value: current_minute;
		monitor "Muc nuoc (m)" value: current_water_level_m with_precision 3;
		monitor "Nguoi-phut nguy hiem" value: danger_person_minutes with_precision 1;
		monitor "Dang co lap nguy hiem (nguoi)" value: stranded_danger_people;
		monitor "An toan tong (%)" value: safe_pct with_precision 2;
		monitor "Thiet hai tong (ty VND)" value: total_econ_damage_bvnd with_precision 3;
		monitor "Do dac tranh duoc (ty VND)" value: movable_saved_bvnd with_precision 3;
		monitor "Nhiem vu tao / xong" value: string(services_created) + " / " + string(services_completed);
	}
}

experiment Headless_Eval title: "Headless Evaluation - Pha 3/4" type: gui {
	parameter "sim_mode" var: sim_mode;
	parameter "flood_scenario" var: flood_scenario;
	parameter "sim_seed" var: sim_seed;
	parameter "water_level_offset_m" var: water_level_offset_m;
	parameter "delay_profile" var: delay_profile;
	parameter "scenario_dir" var: scenario_dir;
	parameter "enable_crowd_channel" var: enable_crowd_channel;
	parameter "enable_local_packing" var: enable_local_packing;
	parameter "CONTENT_PREP_RATE_PER_MIN" var: CONTENT_PREP_RATE_PER_MIN;
	parameter "crowd_events_override" var: crowd_events_override;
	parameter "nb_households" var: nb_households;
	parameter "nb_officials" var: nb_officials;
	parameter "nb_official_boats" var: nb_official_boats;
	parameter "nb_contributors" var: nb_contributors;
	parameter "p_accept_service" var: p_accept_service;
	parameter "run_id" var: run_id;
	parameter "output_dir" var: output_dir;
	parameter "write_logs" var: write_logs;
	parameter "max_cycles" var: max_cycles;
	parameter "light_display_mode" var: light_display_mode;

	output {
		monitor "cycle_done" value: sim_step_no;
		monitor "danger_person_minutes" value: danger_person_minutes;
		monitor "total_econ_damage_bvnd" value: total_econ_damage_bvnd;
		monitor "wall_elapsed_s" value: wall_elapsed_s;
	}
}
