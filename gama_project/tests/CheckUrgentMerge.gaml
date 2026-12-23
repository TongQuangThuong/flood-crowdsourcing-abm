/** Kiểm tra nâng bậc tiếp tế qua tin cộng đồng khi TNV đang đi. */
model CheckUrgentMerge

import "../models/Rescue.gaml"

global {
	bool checks_passed <- false;

	init {
		sim_mode <- "with_cs_ml";
		create household { hh_seq <- 385; hh_id <- "HH_0385"; hh_by_id[hh_id] <- self; }
		create contributor { team_seq <- 1; team_id <- "CON_01"; }
		household h <- first(household);
		contributor c <- first(contributor);
		do create_new_mission(h.hh_id, "household", "phu_hoi_vy_da", h.location,
			"patrol_discovery", "deliver_supply", 2, -1.0, "", 0, 0);
		mission job <- first(mission);

		ask c { do accept_assigned_mission(job, current_node); }
		bool en_route <- job.status = "assigned" and c.current_mission = job and c.state = "en_route";
		create crowd_report {
			report_id <- "REP_0001"; target_id <- h.hh_id; target_loc <- h.location;
			service_type <- "deliver_supply"; triage_tier <- 3;
			observed_minute <- 1; received_minute <- 3;
		}
		current_minute <- 3;
		do ingest_crowd_report_in_matchmaker(first(crowd_report));
		bool merge_ok <- en_route and length(mission) = 1 and job.triage_tier = 3 and job.dedup_count = 1
			and job.report_ids = ["REP_0001"] and job.received_min = 0 and job.last_received_min = 3
			and job.status = "open" and job.assigned_team_id = "" and !mission_contributor_eligible(job)
			and c.current_mission = nil and c.state = "patrolling" and job.dispatched_min = 0;
		// Tin bậc thấp hơn không hạ bậc hoặc thu hồi công việc đang xử lý.
		job.status <- "handling";
		do update_mission_requirements(job, 2, false, false);
		checks_passed <- merge_ok and job.status = "handling" and job.triage_tier = 3;
		write "CheckUrgentMerge=" + checks_passed;
	}
}

experiment CheckUrgentMerge type: gui {
	output { monitor "checks_passed" value: checks_passed; }
}
