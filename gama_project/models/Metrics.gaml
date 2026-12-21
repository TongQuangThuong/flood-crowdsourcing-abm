/** Tổng hợp chỉ số dân cư, sự cố, thiệt hại và xuất năm tệp CSV. */
model Metrics

import "Rescue.gaml"

global {
	string resolved_output_dir <- "";

	// Chi so tong hop tung buoc
	int total_people <- 0;
	int sheltered_people <- 0;
	int safe_at_home_people <- 0;
	int pending_people <- 0;
	int stranded_danger_people <- 0;
	float danger_person_minutes <- 0.0;
	float flooded_bld_pct <- 0.0;
	float awareness_pct <- 0.0;
	float sheltered_pct <- 0.0;
	float safe_at_home_pct <- 0.0;
	float safe_pct <- 0.0;
	float pending_pct <- 0.0;
	float stranded_danger_pct <- 0.0;
	string vulnerable_rescued_pct_str <- "NA";
	string avg_response_min_str <- "NA";
	int false_alarm_trips <- 0;
	int misclassified_handled <- 0;
	float struct_damage_bvnd <- 0.0;
	float movable_damage_bvnd <- 0.0;
	float movable_saved_bvnd <- 0.0;
	float total_econ_damage_bvnd <- 0.0;
	list<string> ts_log_lines <- [];

	string fmt_f(float v, int dec) {
		return string(v with_precision dec);
	}

	string log_min(int t) {
		return (t < 0) ? "" : string(t);
	}

	// =========================================================================
	// Tính chỉ số và ghi log mô phỏng
	// =========================================================================
	action compute_and_record_metrics {
		int n_bld <- length(building);
		flooded_bld_pct <- (n_bld > 0) ? (100.0 * float(building count each.is_flooded) / float(n_bld)) : 0.0;

		int aware_p <- (household where each.aware) sum_of each.household_size;
		sheltered_people <- (household where (each.safety_status = "sheltered")) sum_of each.household_size;
		safe_at_home_people <- (household where (each.safety_status = "safe_at_home")) sum_of each.household_size;
		pending_people <- (household where (each.safety_status = "pending")) sum_of each.household_size;
		stranded_danger_people <- (household where (each.safety_status = "stranded_danger")) sum_of each.household_size;

		awareness_pct <- 100.0 * float(aware_p) / float(total_people);
		sheltered_pct <- 100.0 * float(sheltered_people) / float(total_people);
		safe_at_home_pct <- 100.0 * float(safe_at_home_people) / float(total_people);
		safe_pct <- sheltered_pct + safe_at_home_pct;
		pending_pct <- 100.0 * float(pending_people) / float(total_people);
		stranded_danger_pct <- 100.0 * float(stranded_danger_people) / float(total_people);

		int vuln_needed <- household count (each.vulnerable = 1 and each.ever_needed_rescue);
		int vuln_rescued <- household count (each.vulnerable = 1 and each.ever_needed_rescue and (each.sheltered or each.rescued_safely));
		vulnerable_rescued_pct_str <- (vuln_needed > 0) ? fmt_f(100.0 * float(vuln_rescued) / float(vuln_needed), 4) : "NA";

		list<mission> reached_ms <- mission where (each.arrived_min >= 0);
		if (empty(reached_ms)) {
			avg_response_min_str <- "NA";
		} else {
			float sum_resp <- reached_ms sum_of float(each.arrived_min - each.received_min);
			avg_response_min_str <- fmt_f(sum_resp / float(length(reached_ms)), 4);
		}

		false_alarm_trips <- mission count (each.site_action = "verify_empty");
		misclassified_handled <- mission count (each.site_action = "switch" and each.status = "completed");

		struct_damage_bvnd <- (household sum_of each.struct_damage_vnd) / 1e9;
		movable_damage_bvnd <- (household sum_of each.content_damage_vnd) / 1e9;
		movable_saved_bvnd <- (household sum_of each.content_saved_vnd) / 1e9;
		total_econ_damage_bvnd <- struct_damage_bvnd + movable_damage_bvnd;

		string row_s <- string(sim_step_no) + ","
			+ string(current_minute) + ","
			+ fmt_f(current_water_level_m, 4) + ","
			+ fmt_f(flooded_bld_pct, 4) + ","
			+ fmt_f(awareness_pct, 4) + ","
			+ fmt_f(sheltered_pct, 4) + ","
			+ fmt_f(safe_at_home_pct, 4) + ","
			+ fmt_f(safe_pct, 4) + ","
			+ fmt_f(pending_pct, 4) + ","
			+ string(stranded_danger_people) + ","
			+ fmt_f(stranded_danger_pct, 4) + ","
			+ fmt_f(danger_person_minutes, 2) + ","
			+ vulnerable_rescued_pct_str + ","
			+ string(services_created) + ","
			+ string(services_completed) + ","
			+ avg_response_min_str + ","
			+ string(false_alarm_trips) + ","
			+ string(misclassified_handled) + ","
			+ fmt_f(struct_damage_bvnd, 6) + ","
			+ fmt_f(movable_damage_bvnd, 6) + ","
			+ fmt_f(movable_saved_bvnd, 6) + ","
			+ fmt_f(total_econ_damage_bvnd, 6);
		ts_log_lines << row_s;
	}

	action export_all_logs {
		do export_timeseries;
		do export_missions;
		do export_zone_summary;
		do export_incident_log;
		do export_household_log;
	}

	action export_timeseries {
		// 1. timeseries.csv (301 dong: cycle 0..300)
		string ts_header <- "cycle,minute,water_level_m,flooded_bld_pct,awareness_pct,sheltered_pct,safe_at_home_pct,safe_pct,pending_pct,stranded_danger_people,stranded_danger_pct,danger_person_minutes,vulnerable_rescued_pct,services_created,services_completed,avg_response_min,false_alarm_trips,misclassified_handled,struct_damage_bvnd,movable_damage_bvnd,movable_saved_bvnd,total_econ_damage_bvnd";
		string ts_body <- ts_header;
		loop ln over: ts_log_lines {
			ts_body <- ts_body + "\n" + ln;
		}
		save ts_body to: (resolved_output_dir + "/timeseries.csv") format: "text" rewrite: true;
	}

	action export_missions {
		// 2. missions.csv
		string mis_body <- "mission_id,report_ids,target_id,target_type,subzone,source,requested_service,triage_tier,confidence,assigned_team_id,assigned_team_type,created_min,received_min,dispatched_min,arrived_min,completed_min,status,site_action,served_service,served_incident_id,dedup_count,first_arrival_team_id,first_arrival_site,last_arrived_min"
			+ ",first_road_end,last_observed_min,confirmed_by";
		loop m over: (mission sort_by each.seq_id) {
			string reps_s <- "";
			loop r_id over: m.report_ids {
				reps_s <- (reps_s = "") ? r_id : (reps_s + ";" + r_id);
			}
			string conf_s <- (m.confidence < 0.0) ? "" : fmt_f(m.confidence, 6);
			string disp_s <- (m.dispatched_min < 0) ? "" : string(m.dispatched_min);
			string arr_s <- (m.arrived_min < 0) ? "" : string(m.arrived_min);
			string comp_s <- (m.completed_min < 0) ? "" : string(m.completed_min);
			string srv_svc <- (m.status = "completed") ? m.served_service : "";
			string srv_inc <- (m.status = "completed") ? m.served_incident_id : "";
			mis_body <- mis_body + "\n"
				+ m.m_id + ","
				+ reps_s + ","
				+ m.target_id + ","
				+ m.target_type + ","
				+ m.subzone + ","
				+ m.source + ","
				+ m.requested_service + ","
				+ string(m.triage_tier) + ","
				+ conf_s + ","
				+ m.assigned_team_id + ","
				+ m.assigned_team_type + ","
				+ string(m.created_min) + ","
				+ string(m.received_min) + ","
				+ disp_s + ","
				+ arr_s + ","
				+ comp_s + ","
				+ m.status + ","
				+ m.site_action + ","
				+ srv_svc + ","
				+ srv_inc + ","
				+ string(m.dedup_count) + "," + m.first_arrival_team_id + "," + m.first_arrival_site
				+ "," + log_min(m.last_arrived_min) + "," + m.first_road_end
				+ "," + string(m.last_observed_min) + "," + m.confirmed_by;
		}
		save mis_body to: (resolved_output_dir + "/missions.csv") format: "text" rewrite: true;
	}

	action export_zone_summary {
		// 3. zone_summary.csv (4 vung theo vung cu tru goc cua ho & vi tri doan duong)
		string z_body <- "subzone,households,people,sheltered_people,safe_at_home_people,pending_people,stranded_danger_people,danger_person_minutes,incidents_help_shelter,incidents_deliver_supply,incidents_close_road,incidents_inform_alert,detected_incidents,reached_incidents,completed_incidents,vulnerable_hh_total,vulnerable_hh_needed,vulnerable_hh_detected,vulnerable_hh_reached,vulnerable_hh_rescued,critical_roads_cut,critical_roads_detected,critical_roads_reached,struct_damage_bvnd,movable_damage_bvnd,movable_saved_bvnd,total_econ_damage_bvnd,initial_struct_damage_bvnd,initial_movable_damage_bvnd,window_struct_damage_bvnd,window_movable_damage_bvnd";
		loop sz over: SUBZONES {
			list<household> z_hhs <- hhs_by_subzone[sz];
			int z_hh_cnt <- length(z_hhs);
			int z_ppl <- z_hhs sum_of each.household_size;
			int z_sh <- (z_hhs where (each.safety_status = "sheltered")) sum_of each.household_size;
			int z_home <- (z_hhs where (each.safety_status = "safe_at_home")) sum_of each.household_size;
			int z_pend <- (z_hhs where (each.safety_status = "pending")) sum_of each.household_size;
			int z_str <- (z_hhs where (each.safety_status = "stranded_danger")) sum_of each.household_size;
			float z_dpm <- z_hhs sum_of each.my_danger_person_minutes;

			list<env_incident> z_incs <- env_incident where (each.subzone = sz and each.ever_activated);
			int z_ihs <- z_incs count (each.service_type = "help_shelter");
			int z_ids <- z_incs count (each.service_type = "deliver_supply");
			int z_icr <- z_incs count (each.service_type = "close_road");
			int z_iia <- z_incs count (each.service_type = "inform_alert");
			int z_det <- z_incs count each.detected;
			int z_rch <- z_incs count each.reached;
			int z_cmp <- z_incs count each.resolved;

			list<household> z_vh <- z_hhs where (each.vulnerable = 1);
			int z_vtot <- length(z_vh);
			int z_vneed <- z_vh count each.ever_needed_rescue;
			int z_vdet <- 0;
			int z_vrch <- 0;
			int z_vresc <- 0;
			loop vh over: z_vh {
				if (vh.ever_needed_rescue) {
					if (vh.sheltered or vh.rescued_safely) { z_vresc <- z_vresc + 1; }
					if (incs_by_target contains_key vh.hh_id) {
						bool d_flag <- false;
						bool r_flag <- false;
						loop inc over: incs_by_target[vh.hh_id] {
							if (inc.service_type = "help_shelter") {
								if (inc.detected) { d_flag <- true; }
								if (inc.reached) { r_flag <- true; }
							}
						}
						if (d_flag) { z_vdet <- z_vdet + 1; }
						if (r_flag) { z_vrch <- z_vrch + 1; }
					}
				}
			}

			list<env_incident> z_crit <- z_incs where (each.is_critical_road = 1);
			int z_ccut <- length(z_crit);
			int z_cdet <- z_crit count each.detected;
			int z_crch <- z_crit count each.reached;

			float z_sd <- (z_hhs sum_of each.struct_damage_vnd) / 1e9;
			float z_md <- (z_hhs sum_of each.content_damage_vnd) / 1e9;
			float z_ms <- (z_hhs sum_of each.content_saved_vnd) / 1e9;
			float z_td <- z_sd + z_md;
			float z_isd <- (z_hhs sum_of each.initial_struct_damage_vnd) / 1e9;
			float z_imd <- (z_hhs sum_of each.initial_content_damage_vnd) / 1e9;
			float z_wsd <- z_sd - z_isd;
			float z_wmd <- z_md - z_imd;

			z_body <- z_body + "\n"
				+ sz + ","
				+ string(z_hh_cnt) + ","
				+ string(z_ppl) + ","
				+ string(z_sh) + ","
				+ string(z_home) + ","
				+ string(z_pend) + ","
				+ string(z_str) + ","
				+ fmt_f(z_dpm, 2) + ","
				+ string(z_ihs) + ","
				+ string(z_ids) + ","
				+ string(z_icr) + ","
				+ string(z_iia) + ","
				+ string(z_det) + ","
				+ string(z_rch) + ","
				+ string(z_cmp) + ","
				+ string(z_vtot) + ","
				+ string(z_vneed) + ","
				+ string(z_vdet) + ","
				+ string(z_vrch) + ","
				+ string(z_vresc) + ","
				+ string(z_ccut) + ","
				+ string(z_cdet) + ","
				+ string(z_crch) + ","
				+ fmt_f(z_sd, 6) + ","
				+ fmt_f(z_md, 6) + ","
				+ fmt_f(z_ms, 6) + ","
				+ fmt_f(z_td, 6) + ","
				+ fmt_f(z_isd, 6) + ","
				+ fmt_f(z_imd, 6) + ","
				+ fmt_f(z_wsd, 6) + ","
				+ fmt_f(z_wmd, 6);
		}
		save z_body to: (resolved_output_dir + "/zone_summary.csv") format: "text" rewrite: true;
	}

	action export_incident_log {
		// One row per potential incident. Blank times mean the stage was never
		// observed. Activation can be later than the offline onset or absent.
		string inc_body <- "incident_id,target_id,subzone,service_type,true_priority,onset_minute,activated_min,detected_min,detection_source,reached_min,resolved_min,assisted_packing_min";
		string chunk <- "";
		int row_count <- 0;
		loop inc over: env_incident {
			chunk <- chunk + "\n" + inc.inc_id + "," + inc.target_id + "," + inc.subzone
				+ "," + inc.service_type + "," + string(inc.true_priority) + "," + string(inc.onset_minute)
				+ "," + log_min(inc.activated_min) + "," + log_min(inc.detected_min) + "," + inc.detection_source
				+ "," + log_min(inc.reached_min) + "," + log_min(inc.resolved_min)
				+ "," + fmt_f(inc.assisted_packing_min, 6);
			row_count <- row_count + 1;
			if (row_count mod 100 = 0) { inc_body <- inc_body + chunk; chunk <- ""; }
		}
		save (inc_body + chunk) to: (resolved_output_dir + "/incident_log.csv") format: "text" rewrite: true;
	}

	action export_household_log {
		string hh_body <- "household_id,household_size,subzone,initial_status,initial_upper,first_aware_min,first_warned_min,packing_min,assisted_packing_min,saved_content_ratio,final_status,danger_person_minutes,recovered_routes,final_upper,away_from_home"
			+ ",reacted_min,first_packing_min,local_help_source,local_alert_mission,local_team_id,local_dispatch_min,local_arrival_min,local_end_min,local_assisted_min";
		string chunk <- "";
		int row_count <- 0;
		loop h over: household {
			chunk <- chunk + "\n" + h.hh_id + "," + string(h.household_size) + "," + h.subzone
				+ "," + h.initial_status + "," + string(h.initial_upper) + "," + log_min(h.first_aware_min)
				+ "," + log_min(h.first_warned_min) + "," + fmt_f(h.packing_min, 6)
				+ "," + fmt_f(h.assisted_packing_min, 6) + "," + fmt_f(h.saved_content_ratio, 8)
				+ "," + h.safety_status + "," + fmt_f(h.my_danger_person_minutes, 2)
				+ "," + string(h.replan_count) + "," + string(h.safe_upstairs()) + "," + string(h.away_from_home)
				+ "," + log_min(h.reacted_min) + "," + log_min(h.first_packing_min)
				+ "," + h.local_help_source + "," + h.local_alert_mission + "," + h.local_team_id
				+ "," + log_min(h.local_dispatch_min) + "," + log_min(h.local_arrival_min)
				+ "," + log_min(h.local_end_min) + "," + fmt_f(h.local_assisted_min, 6);
			row_count <- row_count + 1;
			if (row_count mod 100 = 0) { hh_body <- hh_body + chunk; chunk <- ""; }
		}
		save (hh_body + chunk) to: (resolved_output_dir + "/household_log.csv") format: "text" rewrite: true;
	}
}
