/** Bản đồ, lan ngập, đường bộ, tuyến xuồng và sức chứa điểm trú. */
model Environment

global {
	// Mực nước, thời gian và hiển thị
	float water_level_offset_m <- 0.0;
	// Tùy chọn hiển thị độc lập với tính toán và bộ sinh số ngẫu nhiên.
	bool light_display_mode <- false;
	bool show_labels <- true;
	bool enable_dem_color <- false;

	// Buoc thoi gian co dinh 3 phut
	float step <- 3 #mn;
	float STEP_MINUTES <- 3.0;
	float STEP_SECONDS <- 180.0;
	int SIM_TOTAL_MINUTES <- 900;

	// Ngưỡng di chuyển đường bộ và xuồng
	float ROAD_SHALLOW_DEPTH_M <- 0.15;
	float BOAT_EXTRA_DEPTH_OVER_PASS_M <- 0.15; // H >= pass_lvl + 0.15 <=> ngap >= 0.50 m

	// =========================================================================
	// Tep GIS tinh (Pha 1, EPSG:32648) & bien moi truong
	// =========================================================================
	grid_file dem_file <- grid_file("../includes/dem.asc");
	shape_file river_file <- shape_file("../includes/river.shp");
	shape_file roads_file <- shape_file("../includes/roads.shp");
	shape_file buildings_file <- shape_file("../includes/buildings.shp");
	shape_file rescue_file <- shape_file("../includes/rescue_centers.shp");
	geometry shape <- envelope(dem_file);

	list<string> SUBZONES <- ["con_hen", "dong_ba_gia_hoi", "phu_hoi_vy_da", "citadel_high"];
	map<int, int> RC_ACCESS_ROAD_MAP <- [1::170, 2::665, 3::291, 4::1211, 5::1605, 6::129];
	list<int> BOAT_CORRIDOR_ROAD_IDS <- [887, 610]; // Cau Phu Luu (sang Con Hen) va Dap Da

	list<float> flood_curve <- [];
	float current_water_level_m <- 0.0;
	float prev_bfs_water_level_m <- -999.0;
	int sim_step_no <- 0;
	int current_minute <- 0;

	list<dem_cell> river_source_cells <- [];
	list<dem_cell> dry_border_cells <- [];

	// Chuyen doi toa do UTM (EPSG:32648) sang toa do noi bo cua GAMA (suy tu lop GIS da nap)
	float utm_origin_x <- 775000.0;
	float utm_origin_ymax <- 1824950.0;

	// Chi muc tra cuu nhanh O(1) & luoi khong gian 250 m cho tuan tra toc do cao
	map<int, road_segment> road_by_id <- [];
	map<string, road_segment> road_by_target_id <- [];
	map<string, road_segment> road_by_endpoints <- [];
	map<int, rescue_center> rc_by_id <- [];
	map<string, list<road_segment>> roads_by_subzone <- [];
	float SPATIAL_BUCKET_M <- 250.0;
	map<string, list<road_segment>> road_buckets <- [];

	// Do thi & lien thong: tach biet do thi vat ly (moi truong) voi tri thuc cuc bo (tac tu)
	int nb_road_nodes <- 0;
	list<point> road_node_pts <- [];
	map<string, int> node_key_to_id <- [];
	list<list<int>> node_adj_road_ids <- [];
	list<int> open_node_comp <- [];
	list<int> known_open_node_comp <- [];
	list<int> boat_node_comp <- [];
	map<int, list<int>> open_comp_rc_ids <- [];
	map<int, list<int>> boat_comp_rc_ids <- [];
	graph full_road_graph <- nil;       // Mang duong kho (ho chua biet duong tac)
	graph known_open_road_graph <- nil; // Mang duong theo tri thuc da biet cua Matchmaker & doi duong bo
	graph boat_graph <- nil;            // Mang tuyen xuong hop le (duong mo + ngap >= 0.50m + hanh lang song)
	bool open_graph_dirty <- true;
	bool known_graph_dirty <- true;
	bool known_geom_dirty <- true;
	bool boat_graph_dirty <- true;
	bool boat_geom_dirty <- true;
	int access_revision <- 0;
	list<int> matchmaker_known_cut_roads <- [];

	string pad_int(int val, int width) {
		string s <- string(val);
		loop while: (length(s) < width) {
			s <- "0" + s;
		}
		return s;
	}

	string pt_key(point p) {
		int ix <- int(round(p.x * 100.0));
		int iy <- int(round(p.y * 100.0));
		return string(ix) + "_" + string(iy);
	}

	point utm_to_gama(float ux, float uy) {
		return {ux - utm_origin_x, utm_origin_ymax - uy};
	}

	string bucket_key(int bx, int by) {
		return string(bx) + "_" + string(by);
	}

	int get_or_add_node(point p) {
		string k <- pt_key(p);
		if (node_key_to_id contains_key k) {
			return node_key_to_id[k];
		}
		int nid <- nb_road_nodes;
		nb_road_nodes <- nb_road_nodes + 1;
		node_key_to_id[k] <- nid;
		road_node_pts << p;
		node_adj_road_ids << [];
		return nid;
	}

	// =========================================================================
	// Nạp bản đồ, tạo nút giao và xác định đường tiếp cận từng điểm trú.
	// =========================================================================
	action load_gis {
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

		// Xac dinh o nguon song chinh <= 0.50 m
		geometry main_river_geom <- union((river_area where (each.is_source = 1)) collect each.shape);
		river_source_cells <- (dem_cell overlapping main_river_geom) where (each.grid_value <= 0.501);
		ask river_source_cells {
			is_river_cell <- true;
		}
		ask building {
			my_cell <- dem_cell[dem_col, dem_row];
		}

		// Xay chi muc duong & do thi dinh-canh
		ask road_segment {
			target_id <- "RD_" + world.pad_int(road_id, 4);
			is_boat_corridor <- (road_id in BOAT_CORRIDOR_ROAD_IDS);
			p_start <- first(shape.points);
			p_end <- last(shape.points);
			u_node <- world.get_or_add_node(p_start);
			v_node <- world.get_or_add_node(p_end);
			node_adj_road_ids[u_node] << road_id;
			node_adj_road_ids[v_node] << road_id;
			road_by_id[road_id] <- self;
			road_by_target_id[target_id] <- self;
			road_by_endpoints[string(u_node) + "|" + string(v_node)] <- self;
			road_by_endpoints[string(v_node) + "|" + string(u_node)] <- self;
			if (roads_by_subzone contains_key subzone) {
				roads_by_subzone[subzone] << self;
			}
			list<point> r_pts <- shape.points;
			box_xmin <- min(r_pts collect each.x);
			box_xmax <- max(r_pts collect each.x);
			box_ymin <- min(r_pts collect each.y);
			box_ymax <- max(r_pts collect each.y);
			int bx0 <- int(floor(box_xmin / SPATIAL_BUCKET_M));
			int bx1 <- int(floor(box_xmax / SPATIAL_BUCKET_M));
			int by0 <- int(floor(box_ymin / SPATIAL_BUCKET_M));
			int by1 <- int(floor(box_ymax / SPATIAL_BUCKET_M));
			loop bx from: bx0 to: bx1 {
				loop by from: by0 to: by1 {
					string bk <- world.bucket_key(bx, by);
					if (!(road_buckets contains_key bk)) { road_buckets[bk] <- []; }
					road_buckets[bk] << self;
				}
			}
		}
		full_road_graph <- as_edge_graph(list(road_segment));

		ask rescue_center {
			rc_by_id[rc_id] <- self;
			access_road_id <- RC_ACCESS_ROAD_MAP[rc_id];
			access_road <- road_by_id[access_road_id];
			access_node <- access_road.u_node;
			access_point <- road_node_pts[access_node];
		}

		// Hieu chinh chinh xac goc chuyen doi UTM -> GAMA tu RC1 (gis_metadata.json: [775975.25, 1822817.30])
		if (rc_by_id contains_key 1) {
			utm_origin_x <- 775975.25 - rc_by_id[1].location.x;
			utm_origin_ymax <- 1822817.30 + rc_by_id[1].location.y;
		}
	}

	// =========================================================================
	// Cap nhat vat ly: lan ngap 8 huong, road_is_cut, boat_navigable & BFS lien thong
	// =========================================================================
	action update_physical_flood_and_graphs {
		int idx_m <- min(max(0, current_minute), length(flood_curve) - 1);
		current_water_level_m <- flood_curve[idx_m] + water_level_offset_m;

		// 1. Lan ngap 8 huong tren luoi DEM 25m (tang dan khi nuoc len, tinh lai khi nuoc rut)
		if (abs(current_water_level_m - prev_bfs_water_level_m) > 1e-6) {
			if (current_water_level_m <= 0.0) {
				ask dem_cell { flooded_now <- false; }
				dry_border_cells <- [];
			} else if (prev_bfs_water_level_m <= 0.0 or current_water_level_m < prev_bfs_water_level_m) {
				// Khoi dong hoac nuoc rut (nov2023 sau phut 720): BFS day du tu o long song chinh
				ask dem_cell { flooded_now <- false; }
				dry_border_cells <- [];
				list<dem_cell> frontier <- river_source_cells where (each.grid_value <= current_water_level_m);
				ask frontier { flooded_now <- true; }
				loop while: !empty(frontier) {
					list<dem_cell> next_wave <- [];
					ask frontier {
						loop nb over: neighbors {
							if (!nb.flooded_now) {
								if (nb.grid_value <= current_water_level_m) {
									nb.flooded_now <- true;
									next_wave << nb;
								} else {
									dry_border_cells << nb;
								}
							}
						}
					}
					frontier <- next_wave;
				}
				dry_border_cells <- remove_duplicates(dry_border_cells);
			} else {
				// Nuoc tang: mo rong tu bien kho (cho ket qua dong nhat 100% voi BFS day du)
				list<dem_cell> frontier <- [];
				list<dem_cell> still_dry <- [];
				loop c over: dry_border_cells {
					if (!c.flooded_now) {
						if (c.grid_value <= current_water_level_m) {
							c.flooded_now <- true;
							frontier << c;
						} else {
							still_dry << c;
						}
					}
				}
				loop c over: river_source_cells {
					if (!c.flooded_now and c.grid_value <= current_water_level_m) {
						c.flooded_now <- true;
						frontier << c;
					}
				}
				loop while: !empty(frontier) {
					list<dem_cell> next_wave <- [];
					ask frontier {
						loop nb over: neighbors {
							if (!nb.flooded_now) {
								if (nb.grid_value <= current_water_level_m) {
									nb.flooded_now <- true;
									next_wave << nb;
								} else {
									still_dry << nb;
								}
							}
						}
					}
					frontier <- next_wave;
				}
				dry_border_cells <- remove_duplicates(still_dry);
			}
			prev_bfs_water_level_m <- current_water_level_m;
			if (enable_dem_color) {
				ask dem_cell { do update_color; }
			}
		}

		// Cap nhat cum cong trinh (phuc vu flooded_bld_pct & hien thi)
		ask building {
			is_flooded <- (current_water_level_m > 0.0 and my_cell != nil and my_cell.flooded_now and elev_m < current_water_level_m);
		}

		// 2. Cap nhat road_is_cut & boat_navigable tren 1.806 doan duong
		ask road_segment {
			bool prev_cut <- is_cut;
			bool prev_boat <- boat_navigable;

			is_cut <- (current_water_level_m > 0.0 and current_water_level_m >= pass_lvl
				and (is_bridge = 1 or current_water_level_m >= wet_lvl));

			if (is_bridge = 0) {
				if (current_water_level_m > 0.0 and current_water_level_m >= wet_lvl) {
					road_depth_m <- max(0.0, current_water_level_m - (pass_lvl - 0.35));
				} else {
					road_depth_m <- 0.0;
				}
				// Duong mat dat chi cho xuong chay khi chua cat (xe keo xuong) HOAC ngap lien thong >= 0.50 m (H >= pass_lvl + 0.15)
				boat_navigable <- (!is_cut) or (current_water_level_m > 0.0 and current_water_level_m >= wet_lvl and current_water_level_m >= (pass_lvl + BOAT_EXTRA_DEPTH_OVER_PASS_M));
			} else {
				road_depth_m <- (current_water_level_m > 0.0) ? max(0.0, current_water_level_m - pass_lvl) : 0.0;
				// Rieng 2 hanh lang vuot song/tran (Cau Phu Luu sang Con Hen, Dap Da) luon cho xuong hoat dong
				boat_navigable <- (!is_cut) or is_boat_corridor;
			}
			if (!is_cut) {
				is_closed_by_team <- false;
				if (road_id in matchmaker_known_cut_roads) {
					remove road_id from: matchmaker_known_cut_roads;
					known_graph_dirty <- true;
				}
			}
			if (is_cut != prev_cut) { open_graph_dirty <- true; }
			if (boat_navigable != prev_boat) { boat_graph_dirty <- true; }
		}

		// Cap nhat diem tru
		ask rescue_center {
			ground_dry <- (current_water_level_m < elev_m);
			road_access_open <- !access_road.is_cut;
			boat_access_open <- access_road.boat_navigable;
		}

		if (open_graph_dirty or boat_graph_dirty) { access_revision <- access_revision + 1; }
		// 3. Dựng lai do thi & thanh phan lien thong CHI KHI tap canh thay doi
		if (open_graph_dirty) {
			do rebuild_open_graph_and_components;
			open_graph_dirty <- false;
		}
		if (boat_graph_dirty) {
			do rebuild_boat_graph_and_components;
			boat_graph_dirty <- false;
		}
	}

	action rebuild_open_graph_and_components {
		// Chi tinh thanh phan lien thong vat ly bang BFS (~2 ms), khong can dung lai as_edge_graph khong su dung
		open_node_comp <- list_with(nb_road_nodes, -1);
		open_comp_rc_ids <- [];

		int cid <- 0;
		loop s from: 0 to: nb_road_nodes - 1 {
			if (open_node_comp[s] = -1) {
				list<int> q <- [s];
				open_node_comp[s] <- cid;
				int qi <- 0;
				loop while: (qi < length(q)) {
					int u <- q[qi];
					qi <- qi + 1;
					loop rid over: node_adj_road_ids[u] {
						road_segment rd <- road_by_id[rid];
						if (!rd.is_cut) {
							int v <- (rd.u_node = u) ? rd.v_node : rd.u_node;
							if (open_node_comp[v] = -1) {
								open_node_comp[v] <- cid;
								q << v;
							}
						}
					}
				}
				cid <- cid + 1;
			}
		}

		ask rescue_center {
			if (road_access_open) {
				int c <- open_node_comp[access_node];
				if (!(open_comp_rc_ids contains_key c)) {
					open_comp_rc_ids[c] <- [];
				}
				open_comp_rc_ids[c] << rc_id;
			}
		}

		ask road_segment {
			if (is_cut) {
				open_comp_id <- -1;
				open_can_reach_any_shelter <- false;
			} else {
				open_comp_id <- open_node_comp[u_node];
				open_can_reach_any_shelter <- (open_comp_rc_ids contains_key open_comp_id);
			}
		}
	}

	action rebuild_boat_graph_and_components {
		// Chi tinh thanh phan lien thong bang BFS; do thi hinh hoc boat_graph duoc dung tre khi co yeu cau path_between
		boat_geom_dirty <- true;
		boat_node_comp <- list_with(nb_road_nodes, -1);
		boat_comp_rc_ids <- [];

		int cid <- 0;
		loop s from: 0 to: nb_road_nodes - 1 {
			if (boat_node_comp[s] = -1) {
				list<int> q <- [s];
				boat_node_comp[s] <- cid;
				int qi <- 0;
				loop while: (qi < length(q)) {
					int u <- q[qi];
					qi <- qi + 1;
					loop rid over: node_adj_road_ids[u] {
						road_segment rd <- road_by_id[rid];
						if (rd.boat_navigable) {
							int v <- (rd.u_node = u) ? rd.v_node : rd.u_node;
							if (boat_node_comp[v] = -1) {
								boat_node_comp[v] <- cid;
								q << v;
							}
						}
					}
				}
				cid <- cid + 1;
			}
		}

		ask rescue_center {
			if (boat_access_open) {
				int c <- boat_node_comp[access_node];
				if (!(boat_comp_rc_ids contains_key c)) {
					boat_comp_rc_ids[c] <- [];
				}
				boat_comp_rc_ids[c] << rc_id;
			}
		}

		ask road_segment {
			if (!boat_navigable) {
				boat_comp_id <- -1;
				boat_can_reach_any_shelter <- false;
			} else {
				boat_comp_id <- boat_node_comp[u_node];
				boat_can_reach_any_shelter <- (boat_comp_rc_ids contains_key boat_comp_id);
			}
		}
	}

	// Đồ thị theo các đoạn đã biết bị cắt và các tuyến xuồng đi được
	action rebuild_known_open_graph_and_components {
		// Chi tinh thanh phan lien thong bang BFS; do thi hinh hoc known_open_road_graph duoc dung tre khi can path_between
		known_geom_dirty <- true;
		known_open_node_comp <- list_with(nb_road_nodes, -1);

		int cid <- 0;
		loop s from: 0 to: nb_road_nodes - 1 {
			if (known_open_node_comp[s] = -1) {
				list<int> q <- [s];
				known_open_node_comp[s] <- cid;
				int qi <- 0;
				loop while: (qi < length(q)) {
					int u <- q[qi];
					qi <- qi + 1;
					loop rid over: node_adj_road_ids[u] {
						if (!(rid in matchmaker_known_cut_roads)) {
							road_segment rd <- road_by_id[rid];
							int v <- (rd.u_node = u) ? rd.v_node : rd.u_node;
							if (known_open_node_comp[v] = -1) {
								known_open_node_comp[v] <- cid;
								q << v;
							}
						}
					}
				}
				cid <- cid + 1;
			}
		}
	}

	action ensure_known_geom_graph {
		if (known_geom_dirty) {
			if (empty(matchmaker_known_cut_roads)) {
				known_open_road_graph <- full_road_graph;
			} else {
				list<road_segment> k_rds <- road_segment where (!(each.road_id in matchmaker_known_cut_roads));
				known_open_road_graph <- empty(k_rds) ? nil : as_edge_graph(k_rds);
			}
			known_geom_dirty <- false;
		}
	}

	action ensure_boat_geom_graph {
		if (boat_geom_dirty) {
			list<road_segment> nav_rds <- road_segment where (each.boat_navigable);
			boat_graph <- empty(nav_rds) ? nil : as_edge_graph(nav_rds);
			boat_geom_dirty <- false;
		}
	}

	road_segment resolve_path_edge(geometry e_geom, int from_node) {
		if (e_geom = nil) { return nil; }
		list<point> pts <- e_geom.points;
		if (length(pts) >= 2) {
			string k1 <- pt_key(first(pts));
			string k2 <- pt_key(last(pts));
			if ((node_key_to_id contains_key k1) and (node_key_to_id contains_key k2)) {
				int na <- node_key_to_id[k1];
				int nb <- node_key_to_id[k2];
				string ek <- string(na) + "|" + string(nb);
				if (road_by_endpoints contains_key ek) {
					return road_by_endpoints[ek];
				}
			}
		}
		return nil;
	}
}

// =============================================================================
// Cac lop dia ly & moi truong
// =============================================================================
grid dem_cell file: dem_file neighbors: 8 use_regular_agents: false use_individual_shapes: false {
	bool is_river_cell <- false;
	bool flooded_now <- false;

	action update_color {
		if (light_display_mode) {
			color <- rgb(245, 244, 238);
		} else if (current_water_level_m > 0.0 and flooded_now and !is_river_cell) {
			float d <- min(2.5, max(0.0, current_water_level_m - grid_value));
			color <- rgb(int(max(24, 152 - d * 48)), int(max(96, 206 - d * 40)), 242);
		} else if (is_river_cell) {
			color <- rgb(64, 134, 186);
		} else {
			color <- rgb(242, 240, 233);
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
	string target_id;
	string road_name;
	string highway;
	string subzone;
	float length_m;
	int is_bridge;
	float pass_lvl;
	float wet_lvl;
	int is_crit;

	bool is_cut <- false;
	float road_depth_m <- 0.0;
	bool boat_navigable <- true;
	bool is_boat_corridor <- false;
	bool is_closed_by_team <- false;

	point p_start;
	point p_end;
	int u_node;
	int v_node;
	int open_comp_id <- 0;
	int boat_comp_id <- 0;
	bool open_can_reach_any_shelter <- true;
	bool boat_can_reach_any_shelter <- true;
	float box_xmin;
	float box_xmax;
	float box_ymin;
	float box_ymax;

	aspect default {
		if (is_crit = 1) {
			draw shape + 6 color: (is_cut ? rgb(185, 28, 28) : rgb(220, 38, 38));
		} else if (is_bridge = 1) {
			draw shape + 3 color: (is_cut ? rgb(234, 88, 12) : rgb(15, 23, 42));
		} else if (is_cut) {
			draw shape color: rgb(37, 99, 235) width: 1.4;
		} else {
			draw shape color: rgb(100, 116, 139) width: 0.8;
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
			draw shape color: rgb(59, 130, 246) border: rgb(29, 78, 216) width: 0.3;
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
	int occupied <- 0;
	int access_road_id;
	road_segment access_road;
	int access_node;
	point access_point;
	bool ground_dry <- true;
	bool road_access_open <- true;
	bool boat_access_open <- true;

	int remaining_capacity {
		return capacity - occupied;
	}

	bool try_admit(int group_size, bool via_boat) {
		bool access_ok <- via_boat ? boat_access_open : road_access_open;
		if (!access_ok) { return false; }
		if (remaining_capacity() < group_size) { return false; }
		occupied <- occupied + group_size;
		return true;
	}

	aspect default {
		float fill_ratio <- (capacity > 0) ? (float(occupied) / float(capacity)) : 0.0;
		rgb brd <- (fill_ratio >= 0.95) ? rgb(185, 28, 28) : rgb(21, 128, 61);
		draw circle(36) color: #white border: brd width: 2.5;
		draw cross(26, 8) color: brd;
		if (show_labels) {
			draw ("RC" + rc_id + " (" + occupied + "/" + capacity + ")") at: location + {-60, -44} color: rgb(20, 83, 45) font: font("Arial", 8, #bold);
		}
	}
}
