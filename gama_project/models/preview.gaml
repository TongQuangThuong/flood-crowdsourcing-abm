/**
 * Name: preview
 * Description: Ban do GIS tinh khu vuc Phuc Xa - Phuc Tan - Chuong Duong Do
 *              (phuong Hong Ha, TP. Ha Noi)
 *              (Mo hinh da tac tu chinh se duoc tao sau.)
 */
model preview

global {
	// Duong dan du lieu GIS da chuan hoa o Pha 1 (EPSG:32648)
	grid_file dem_file <- grid_file("../includes/dem.asc");
	shape_file river_file <- shape_file("../includes/river.shp");
	shape_file dyke_file <- shape_file("../includes/dyke.shp");
	shape_file roads_file <- shape_file("../includes/roads.shp");
	shape_file buildings_file <- shape_file("../includes/buildings.shp");
	shape_file rescue_file <- shape_file("../includes/rescue_centers.shp");

	// Khung khong gian bam sat luoi DEM 25 m (2.775 m x 2.625 m)
	geometry shape <- envelope(dem_file);

	// Tuy chon hien thi khi trinh chieu
	bool show_dem <- true;
	bool show_labels <- true;
	float preview_water_level <- 0.0;

	int nb_outside_buildings <- 0;
	int nb_inside_buildings <- 0;
	int nb_flooded_buildings <- 0;

	init {
		create river_area from: river_file with: [river_name::string(read("name"))];
		create dyke_line from: dyke_file with: [
			dyke_name::string(read("name")),
			elev_m::float(read("elev_m"))
		];
		create road_segment from: roads_file with: [
			road_id::int(read("road_id")),
			road_name::string(read("name")),
			zone::string(read("zone")),
			is_crit::int(read("is_crit"))
		];
		create building from: buildings_file with: [
			bld_id::int(read("bld_id")),
			zone::string(read("zone")),
			elev_m::float(read("elev_m")),
			is_safe::int(read("is_safe"))
		];
		create rescue_center from: rescue_file with: [
			rc_id::int(read("rc_id")),
			rc_name::string(read("name")),
			elev_m::float(read("elev_m"))
		];

		nb_outside_buildings <- building count (each.zone = "outside_dyke");
		nb_inside_buildings <- building count (each.zone = "inside_dyke");

		// Danh dau vung lien thong thuy luc voi long song o dinh 11,30 m (khong tran qua de 13,5 m)
		list<dem_cell> frontier <- dem_cell where (each.grid_value <= 6.0);
		ask frontier {
			in_floodplain <- true;
		}
		loop while: !empty(frontier) {
			list<dem_cell> next_wave <- [];
			ask frontier {
				loop nb over: neighbors {
					if (!nb.in_floodplain and nb.grid_value <= 11.30) {
						nb.in_floodplain <- true;
						next_wave << nb;
					}
				}
			}
			frontier <- next_wave;
		}

		do refresh_dem_colors;
		write "[PREVIEW] Da nap thanh cong ban do GIS Ha Noi (EPSG:32648):";
		write "  - Duong bo: " + length(road_segment) + " doan (" + (road_segment count (each.is_crit = 1)) + " tuyen xung yeu)";
		write "  - Cong trinh: " + length(building) + " (ngoai de: " + nb_outside_buildings + ", trong de: " + nb_inside_buildings + ")";
		write "  - Diem so tan an toan: " + length(rescue_center);
	}

	action refresh_dem_colors {
		ask dem_cell {
			do update_color;
		}
		if (preview_water_level <= 0.0) {
			nb_flooded_buildings <- 0;
		} else {
			nb_flooded_buildings <- building count (each.zone = "outside_dyke" and each.elev_m < preview_water_level);
		}
	}
}

grid dem_cell file: dem_file neighbors: 8 use_regular_agents: false use_individual_shapes: false {
	bool in_floodplain <- false;

	action update_color {
		if (preview_water_level > 0.0 and in_floodplain and grid_value <= preview_water_level and grid_value > 6.0) {
			float depth <- min(3.0, preview_water_level - grid_value);
			int r_val <- int(max(18, 130 - depth * 38));
			int g_val <- int(max(95, 198 - depth * 34));
			color <- rgb(r_val, g_val, 240);
		} else if (!show_dem) {
			color <- rgb(244, 243, 238);
		} else if (grid_value <= 6.0) {
			color <- rgb(74, 144, 194);
		} else if (grid_value < 9.0) {
			color <- rgb(186, 224, 174);
		} else if (grid_value < 10.4) {
			color <- rgb(228, 235, 178);
		} else if (grid_value < 11.3) {
			color <- rgb(243, 226, 176);
		} else if (grid_value < 13.5) {
			color <- rgb(230, 224, 214);
		} else {
			color <- rgb(214, 206, 196);
		}
	}
}

species river_area {
	string river_name;
	aspect default {
		draw shape color: rgb(66, 138, 192) border: rgb(38, 92, 134) width: 1.2;
	}
}

species dyke_line {
	string dyke_name;
	float elev_m;
	aspect default {
		draw shape + 10 color: rgb(154, 52, 18);
	}
}

species road_segment {
	int road_id;
	string road_name;
	string zone;
	int is_crit;

	aspect default {
		if (is_crit = 1) {
			draw shape + 8 color: rgb(220, 38, 38);
			if (show_labels and road_name != "") {
				draw road_name at: location + {18, -12} color: rgb(153, 27, 27) font: font("Arial", 9, #bold);
			}
		} else {
			draw shape color: rgb(71, 85, 105) width: 1.0;
		}
	}
}

species building {
	int bld_id;
	string zone;
	float elev_m;
	int is_safe;

	aspect default {
		if (zone = "outside_dyke") {
			bool flooded <- (preview_water_level > 0.0 and elev_m < preview_water_level);
			draw shape color: (flooded ? rgb(29, 78, 216) : rgb(224, 122, 95)) border: rgb(160, 82, 60) width: 0.3;
		} else {
			draw shape color: rgb(195, 204, 214) border: rgb(148, 163, 184) width: 0.3;
		}
	}
}

species rescue_center {
	int rc_id;
	string rc_name;
	float elev_m;

	aspect default {
		draw circle(38) color: #white border: rgb(21, 128, 61) width: 2.5;
		draw cross(30, 10) color: rgb(21, 128, 61);
		if (show_labels) {
			draw ("RC" + rc_id + ": " + rc_name) at: location + {-220, -48} color: rgb(20, 83, 45) font: font("Arial", 8.5, #bold);
		}
	}
}

experiment Preview_Map title: "Xem ban do GIS tinh - Pha 1" type: gui {
	parameter "Hien thi nen cao do DEM" var: show_dem category: "Hien thi" on_change: {
		ask simulation { do refresh_dem_colors; }
		do update_outputs;
	};
	parameter "Hien nhan dia danh" var: show_labels category: "Hien thi" on_change: {
		do update_outputs;
	};
	parameter "Muc nuoc tham chieu (m) [0: tat | 10.4: lu vua | 11.3: Yagi]" var: preview_water_level
		min: 0.0 max: 11.3 step: 0.1 category: "Kiem tra muc ngap" on_change: {
		ask simulation { do refresh_dem_colors; }
		do update_outputs;
	};

	output {
		display "Ban do Phuc Xa - Phuc Tan - Chuong Duong Do" type: 2d background: rgb(244, 243, 238) antialias: true {
			grid dem_cell;
			species river_area aspect: default;
			species building aspect: default;
			species road_segment aspect: default;
			species dyke_line aspect: default;
			species rescue_center aspect: default;

			overlay position: {12#px, 12#px} size: {265#px, 215#px} background: #white transparency: 0.12 border: rgb(148, 163, 184) rounded: true {
				draw "CHU GIAI BAN DO (EPSG:32648)" at: {14#px, 22#px} color: #black font: font("Arial", 10, #bold);
				draw rectangle(16#px, 10#px) at: {22#px, 44#px} color: rgb(66, 138, 192);
				draw "Song Hong" at: {38#px, 48#px} color: #black font: font("Arial", 9, #plain);

				draw rectangle(16#px, 6#px) at: {22#px, 66#px} color: rgb(154, 52, 18);
				draw "De huu Hong (ep cao trinh >= 13,5 m)" at: {38#px, 70#px} color: #black font: font("Arial", 9, #plain);

				draw rectangle(16#px, 10#px) at: {22#px, 88#px} color: rgb(224, 122, 95);
				draw "Nha ngoai de (1.600 cong trinh)" at: {38#px, 92#px} color: #black font: font("Arial", 9, #plain);

				draw rectangle(16#px, 10#px) at: {22#px, 110#px} color: rgb(195, 204, 214) border: rgb(148, 163, 184);
				draw "Nha trong de (800 cong trinh an toan)" at: {38#px, 114#px} color: #black font: font("Arial", 9, #plain);

				draw rectangle(16#px, 3#px) at: {22#px, 132#px} color: rgb(71, 85, 105);
				draw "Mang luoi duong bo (689 doan)" at: {38#px, 136#px} color: #black font: font("Arial", 9, #plain);

				draw rectangle(16#px, 6#px) at: {22#px, 154#px} color: rgb(220, 38, 38);
				draw "3 tuyen duong xung yeu (is_crit = 1)" at: {38#px, 158#px} color: #black font: font("Arial", 9, #plain);

				draw circle(6#px) at: {22#px, 176#px} color: rgb(21, 128, 61);
				draw "5 diem so tan an toan (>= 13,5 m)" at: {38#px, 180#px} color: #black font: font("Arial", 9, #plain);

				draw rectangle(16#px, 10#px) at: {22#px, 198#px} color: rgb(70, 150, 240);
				draw "Vung ngap theo muc nuoc tham chieu" at: {38#px, 202#px} color: #black font: font("Arial", 9, #plain);
			}
		}

		monitor "So doan duong bo" value: length(road_segment);
		monitor "Tuyen duong xung yeu" value: road_segment count (each.is_crit = 1);
		monitor "Nha ngoai de" value: nb_outside_buildings;
		monitor "Nha trong de (an toan)" value: nb_inside_buildings;
		monitor "Diem so tan an toan" value: length(rescue_center);
		monitor "Nha ngoai de bi ngap (muc tham chieu)" value: nb_flooded_buildings;
	}
}
