/**
 * Name: preview
 * Description: Ban do GIS tinh trung tam ha luu song Huong, TP. Hue (Pha 1, V2.1)
 *              Hien thi DEM FABDEM V1-2 (25 m), thuy vuc, cum cong trinh 50 m theo
 *              4 vung, mang duong bo (giu cau Phu Luu & Dap Da), 4 doan xung yeu
 *              va 6 diem tru gia lap tren ca hai bo.
 *              Tu dong tam dung (do pause) khi bam Play o ban xem truoc.
 */
model preview

global {
	// Duong dan du lieu GIS TP. Hue da chuan hoa o Pha 1 (EPSG:32648)
	grid_file dem_file <- grid_file("../includes/dem.asc");
	shape_file river_file <- shape_file("../includes/river.shp");
	shape_file roads_file <- shape_file("../includes/roads.shp");
	shape_file buildings_file <- shape_file("../includes/buildings.shp");
	shape_file rescue_file <- shape_file("../includes/rescue_centers.shp");

	// Khung khong gian bam sat luoi DEM 25 m (3.275 m x 3.400 m, 131 x 136 o)
	geometry shape <- envelope(dem_file);

	// Tuy chon hien thi & thanh truot kiem tra muc ngap theo thang Kim Long (m)
	bool show_dem <- true;
	bool show_labels <- true;
	float preview_water_level <- 0.0;

	int nb_con_hen_clusters <- 0;
	int nb_dong_ba_clusters <- 0;
	int nb_phu_hoi_clusters <- 0;
	int nb_citadel_clusters <- 0;
	int nb_flooded_clusters <- 0;
	int nb_cut_roads <- 0;
	int nb_bridges <- 0;

	list<dem_cell> river_source_cells <- [];

	init {
		create river_area from: river_file with: [
			river_name::string(read("name")),
			water_type::string(read("water_type")),
			is_source::int(read("is_source"))
		];
		create road_segment from: roads_file with: [
			road_id::int(read("road_id")),
			road_name::string(read("name")),
			highway::string(read("highway")),
			subzone::string(read("subzone")),
			length_m::float(read("length_m")),
			is_bridge::int(read("is_bridge")),
			pass_lvl::float(read("pass_lvl")),
			wet_lvl::float(read("wet_lvl")),
			is_crit::int(read("is_crit"))
		];
		create building from: buildings_file with: [
			bld_id::int(read("bld_id")),
			subzone::string(read("subzone")),
			area_m2::float(read("area_m2")),
			n_foot::int(read("n_foot")),
			dem_col::int(read("dem_col")),
			dem_row::int(read("dem_row")),
			elev_m::float(read("elev_m")),
			levels::int(read("levels"))
		];
		create rescue_center from: rescue_file with: [
			rc_id::int(read("rc_id")),
			rc_name::string(read("name")),
			subzone::string(read("subzone")),
			elev_m::float(read("elev_m")),
			capacity::int(read("capacity"))
		];

		// Xac dinh o long song chinh (is_source = 1, da khac <= 0.50 m) lam nguon lan ngap 8 huong
		// Khong lay cac ho/ao mat nuoc roi (is_source = 0) lam nguon lan ngap
		geometry main_river_geom <- union((river_area where (each.is_source = 1)) collect each.shape);
		river_source_cells <- (dem_cell overlapping main_river_geom) where (each.grid_value <= 0.501);
		ask river_source_cells {
			is_river_cell <- true;
		}

		// Gan lien ket moi cum nha toi o DEM chua trong tam cua cum
		ask building {
			my_cell <- dem_cell[dem_col, dem_row];
		}

		nb_con_hen_clusters <- building count (each.subzone = "con_hen");
		nb_dong_ba_clusters <- building count (each.subzone = "dong_ba_gia_hoi");
		nb_phu_hoi_clusters <- building count (each.subzone = "phu_hoi_vy_da");
		nb_citadel_clusters <- building count (each.subzone = "citadel_high");
		nb_bridges <- road_segment count (each.is_bridge = 1);

		do refresh_flood_preview;

		write "[PREVIEW HUE] Da nap thanh cong ban do GIS TP. Hue (EPSG:32648):";
		write "  - Luoi FABDEM V1-2 25 m: " + length(dem_cell) + " o (long song khac <= 0.50 m: " + length(river_source_cells) + " o)";
		write "  - Thuy vuc: " + length(river_area) + " doi tuong (" + (river_area count (each.is_source = 1)) + " song chinh)";
		write "  - Duong bo: " + length(road_segment) + " doan (" + nb_bridges + " cau/tran, " + (road_segment count (each.is_crit = 1)) + " doan xung yeu)";
		write "  - Cum cong trinh 50 m: " + length(building) + " (Con Hen: " + nb_con_hen_clusters + ", Dong Ba-Gia Hoi: " + nb_dong_ba_clusters + ", Phu Hoi-Vy Da: " + nb_phu_hoi_clusters + ", Kinh thanh: " + nb_citadel_clusters + ")";
		write "  - Diem tru gia lap: " + length(rescue_center) + " diem (tong suc chua " + (rescue_center sum_of each.capacity) + " nguoi)";
	}

	// Ban xem truoc tinh: tu dong tam dung ngay khi nguoi dung bam Play
	reflex pause_preview_mode {
		do pause;
	}

	action refresh_flood_preview {
		ask dem_cell {
			flooded_now <- false;
		}
		if (preview_water_level > 0.0) {
			list<dem_cell> frontier <- river_source_cells where (each.grid_value <= preview_water_level);
			ask frontier {
				flooded_now <- true;
			}
			loop while: !empty(frontier) {
				list<dem_cell> next_wave <- [];
				ask frontier {
					loop nb over: neighbors {
						if (!nb.flooded_now and nb.grid_value <= preview_water_level) {
							nb.flooded_now <- true;
							next_wave << nb;
						}
					}
				}
				frontier <- next_wave;
			}
		}

		ask dem_cell {
			do update_color;
		}
		ask building {
			is_flooded <- (preview_water_level > 0.0 and my_cell != nil and my_cell.flooded_now and elev_m < preview_water_level);
		}
		ask road_segment {
			// wet_lvl = muc nuoc thap nhat lan 8 huong tu song toi doan duong.
			// Cau va tran dung nguong rieng, doc lai trang thai ca khi nuoc rut.
			is_cut <- (preview_water_level > 0.0 and preview_water_level >= pass_lvl
				and (is_bridge = 1 or preview_water_level >= wet_lvl));
		}

		nb_flooded_clusters <- building count (each.is_flooded);
		nb_cut_roads <- road_segment count (each.is_cut);
	}
}

grid dem_cell file: dem_file neighbors: 8 use_regular_agents: false use_individual_shapes: false {
	bool is_river_cell <- false;
	bool flooded_now <- false;

	action update_color {
		if (preview_water_level > 0.0 and flooded_now and !is_river_cell) {
			float depth <- min(2.5, max(0.0, preview_water_level - grid_value));
			int r_val <- int(max(24, 152 - depth * 48));
			int g_val <- int(max(96, 206 - depth * 40));
			color <- rgb(r_val, g_val, 242);
		} else if (!show_dem) {
			color <- rgb(245, 244, 238);
		} else if (is_river_cell) {
			color <- rgb(64, 134, 186);
		} else if (grid_value < 2.5) {
			color <- rgb(178, 222, 168);
		} else if (grid_value < 3.5) {
			color <- rgb(218, 232, 174);
		} else if (grid_value < 4.3) {
			color <- rgb(240, 224, 174);
		} else if (grid_value < 5.05) {
			color <- rgb(232, 214, 184);
		} else {
			color <- rgb(218, 208, 198);
		}
	}
}

species river_area {
	string river_name;
	string water_type;
	int is_source;

	aspect default {
		if (is_source = 1) {
			draw shape color: rgb(62, 132, 186) border: rgb(35, 88, 130) width: 1.0;
		} else {
			draw shape color: rgb(186, 222, 235) border: rgb(125, 175, 196) width: 0.6;
		}
	}
}

species road_segment {
	int road_id;
	string road_name;
	string highway;
	string subzone;
	float length_m;
	int is_bridge;
	float pass_lvl;
	float wet_lvl;
	int is_crit;
	bool is_cut <- false;

	aspect default {
		if (is_crit = 1) {
			draw shape + 7 color: (is_cut ? rgb(185, 28, 28) : rgb(220, 38, 38));
			if (show_labels and road_name != "") {
				draw (road_name + " (" + string(pass_lvl) + "m)") at: location + {16, -10} color: rgb(153, 27, 27) font: font("Arial", 8.5, #bold);
			}
		} else if (is_bridge = 1) {
			draw shape + 4 color: (is_cut ? rgb(234, 88, 12) : rgb(15, 23, 42));
		} else if (is_cut) {
			draw shape color: rgb(37, 99, 235) width: 1.4;
		} else {
			draw shape color: rgb(71, 85, 105) width: 0.9;
		}
	}
}

species building {
	int bld_id;
	string subzone;
	float area_m2;
	int n_foot;
	int dem_col;
	int dem_row;
	float elev_m;
	int levels;
	dem_cell my_cell <- nil;
	bool is_flooded <- false;

	aspect default {
		if (is_flooded) {
			draw shape color: rgb(29, 78, 216) border: rgb(15, 45, 140) width: 0.3;
		} else if (subzone = "con_hen") {
			draw shape color: rgb(217, 119, 6) border: rgb(146, 64, 14) width: 0.3;
		} else if (subzone = "dong_ba_gia_hoi") {
			draw shape color: rgb(224, 122, 95) border: rgb(155, 76, 56) width: 0.3;
		} else if (subzone = "phu_hoi_vy_da") {
			draw shape color: rgb(95, 141, 139) border: rgb(56, 94, 92) width: 0.3;
		} else {
			draw shape color: rgb(168, 178, 190) border: rgb(115, 128, 145) width: 0.3;
		}
	}
}

species rescue_center {
	int rc_id;
	string rc_name;
	string subzone;
	float elev_m;
	int capacity;

	aspect default {
		draw circle(36) color: #white border: rgb(21, 128, 61) width: 2.4;
		draw cross(28, 9) color: rgb(21, 128, 61);
		if (show_labels) {
			point lbl_off <- (rc_id = 3) ? {-160, 56} : {-140, -45};
			draw ("RC" + rc_id + ": " + rc_name) at: location + lbl_off color: rgb(20, 83, 45) font: font("Arial", 8, #bold);
		}
	}
}

experiment Preview_Hue_Map title: "Xem ban do GIS tinh TP. Hue - Pha 1" type: gui {
	parameter "Hien thi nen cao do FABDEM" var: show_dem category: "Hien thi" on_change: {
		ask simulation { do refresh_flood_preview; }
		do update_outputs;
	};
	parameter "Hien nhan dia danh" var: show_labels category: "Hien thi" on_change: {
		do update_outputs;
	};
	parameter "Muc nuoc Kim Long (m) [0: tat | 2.0 | 3.5 | 4.30 | 5.05]" var: preview_water_level
		min: 0.0 max: 5.05 step: 0.05 category: "Kiem tra muc ngap" on_change: {
		ask simulation { do refresh_flood_preview; }
		do update_outputs;
	};

	output {
		display "Ban do GIS TP. Hue (EPSG 32648)" type: java2D background: rgb(245, 244, 238) antialias: true {
			grid dem_cell;
			species river_area aspect: default refresh: false;
			species building aspect: default;
			species road_segment aspect: default;
			species rescue_center aspect: default;

			overlay position: {12#px, 12#px} size: {285#px, 270#px} background: #white transparency: 0.12 border: rgb(148, 163, 184) rounded: true {
				draw "CHU GIAI BAN DO TP. HUE (EPSG:32648)" at: {12#px, 20#px} color: #black font: font("Arial", 9.5, #bold);

				draw rectangle(16#px, 10#px) at: {20#px, 40#px} color: rgb(62, 132, 186);
				draw "Song chinh (Huong, Dong Ba, Nhu Y)" at: {36#px, 44#px} color: #black font: font("Arial", 8.5, #plain);

				draw rectangle(16#px, 10#px) at: {20#px, 60#px} color: rgb(186, 222, 235) border: rgb(125, 175, 196);
				draw "Mat nuoc roi / Hao (>= 5.000 m2)" at: {36#px, 64#px} color: #black font: font("Arial", 8.5, #plain);

				draw rectangle(16#px, 10#px) at: {20#px, 80#px} color: rgb(217, 119, 6);
				draw "Cum nha Con Hen (o 50 m)" at: {36#px, 84#px} color: #black font: font("Arial", 8.5, #plain);

				draw rectangle(16#px, 10#px) at: {20#px, 100#px} color: rgb(224, 122, 95);
				draw "Cum nha Dong Ba - Gia Hoi" at: {36#px, 104#px} color: #black font: font("Arial", 8.5, #plain);

				draw rectangle(16#px, 10#px) at: {20#px, 120#px} color: rgb(95, 141, 139);
				draw "Cum nha Phu Hoi - Vy Da" at: {36#px, 124#px} color: #black font: font("Arial", 8.5, #plain);

				draw rectangle(16#px, 10#px) at: {20#px, 140#px} color: rgb(168, 178, 190);
				draw "Cum nha Kinh thanh (vung cao)" at: {36#px, 144#px} color: #black font: font("Arial", 8.5, #plain);

				draw rectangle(16#px, 3#px) at: {20#px, 160#px} color: rgb(71, 85, 105);
				draw "Duong bo lien thong (cau: dam)" at: {36#px, 164#px} color: #black font: font("Arial", 8.5, #plain);

				draw rectangle(16#px, 6#px) at: {20#px, 180#px} color: rgb(220, 38, 38);
				draw "4 doan xung yeu (Dap Da, Phu Luu...)" at: {36#px, 184#px} color: #black font: font("Arial", 8.5, #plain);

				draw circle(6#px) at: {20#px, 200#px} color: rgb(21, 128, 61);
				draw "6 diem tru gia lap (hai bo)" at: {36#px, 204#px} color: #black font: font("Arial", 8.5, #plain);

				draw rectangle(16#px, 10#px) at: {20#px, 222#px} color: rgb(29, 78, 216);
				draw "Vung/nha ngap theo muc Kim Long" at: {36#px, 226#px} color: #black font: font("Arial", 8.5, #plain);
				draw "© OpenStreetMap contributors (ODbL)" at: {12#px, 245#px} color: #black font: font("Arial", 8, #plain);
				draw "Microsoft (CDLA) | FABDEM (CC BY-NC-SA 4.0)" at: {12#px, 259#px} color: #black font: font("Arial", 8, #plain);
			}
		}

		monitor "Cum nha 50 m (tong)" value: length(building);
		monitor "Cum nha Con Hen" value: nb_con_hen_clusters;
		monitor "Cum nha bi ngap (muc Kim Long)" value: nb_flooded_clusters;
		monitor "Doan duong bo (tong)" value: length(road_segment);
		monitor "Doan duong bi cat" value: nb_cut_roads;
		monitor "Doan xung yeu (is_crit=1)" value: road_segment count (each.is_crit = 1);
		monitor "Diem tru gia lap" value: length(rescue_center);
	}
}
