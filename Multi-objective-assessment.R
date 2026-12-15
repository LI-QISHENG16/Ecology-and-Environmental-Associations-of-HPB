# Multi-objective assessment of metro carriage operating conditions
#
# Required inputs in the working directory:
#   metadata_env3.csv:
#     SampleID, Season, Temp, RH, Out_T, Out_RH (or Out_RH(%))
#     EventID is preferred. Line, Date, and Time can also define events.
#   multi_objective_grid.csv:
#     Position, Season, T, RH, HPB, ppd
#
# The HPB and ppd columns contain predictions computed upstream.
# Temperatures are in degrees Celsius. RH, HPB, and ppd are percentages.
# Air-treatment load is expressed in kW per carriage.
#
# Install required packages once:
# install.packages(c("ggplot2", "writexl"))
#
# Set export_html to TRUE for an interactive Pareto figure:
# install.packages(c("plotly", "htmlwidgets"))

# 1. Study settings ----------------------------------------------------------

env_file <- "metadata_env3.csv"
grid_file <- "multi_objective_grid.csv"
output_dir <- paste0(
  "Pareto_TOPSIS_mean_load_",
  format(Sys.time(), "%Y%m%d_%H%M%S")
)
export_html <- FALSE

packages <- c("ggplot2", "writexl")
if (export_html) packages <- c(packages, "plotly", "htmlwidgets")
missing_packages <- packages[
  !vapply(packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_packages)) {
  stop("Install the required packages: ", paste(missing_packages, collapse = ", "))
}
library(ggplot2)

pressure_kPa <- 101.325
n_units <- 2L
supply_m3h_per_unit <- 4000
outdoor_m3h_per_unit <- 1270
tol <- 1e-12

season_order <- c("Summer", "Winter")
interface_colors <- c("Contact surface" = "#F4A7A3", "Vent" = "#67D5D4")
interface_order <- names(interface_colors)

objectives <- c("HPB", "ppd", "Energy_mean_kW")
weight_cols <- c("w_HPB", "w_PPD", "w_Load")
methods <- c("Pareto min-max", "Full-grid min-max", "Pareto vector")
baseline_method <- methods[1]

scenarios <- data.frame(
  Scenario = c("Balanced", "HPBRA priority", "Comfort priority", "Load priority"),
  w_HPB  = c(1 / 3, 0.50, 0.25, 0.25),
  w_PPD  = c(1 / 3, 0.25, 0.50, 0.25),
  w_Load = c(1 / 3, 0.25, 0.25, 0.50)
)

weight_divisions <- 20L
local_radius <- 0.10

# 2. Read and validate inputs ------------------------------------------------

read_input <- function(path) {
  data <- read.csv(
    path, fileEncoding = "UTF-8-BOM", check.names = FALSE,
    colClasses = "character"
  )
  names(data) <- trimws(names(data))
  if (!nrow(data)) stop("Empty input file: ", path)
  if (anyDuplicated(names(data))) stop("Duplicate column names in: ", path)
  data
}

require_columns <- function(data, columns, source) {
  missing <- setdiff(columns, names(data))
  if (length(missing)) {
    stop(source, " is missing columns: ", paste(missing, collapse = ", "))
  }
}

as_number <- function(x, label) {
  value <- suppressWarnings(as.numeric(trimws(x)))
  bad <- which(!is.finite(value))
  if (length(bad)) stop("Invalid ", label, " at data row ", bad[1])
  value
}

text_key <- function(x, label) {
  value <- trimws(x)
  if (anyNA(value) || any(!nzchar(value))) stop("Missing ", label)
  value
}

season_key <- function(x) {
  labels <- c(summer = "Summer", winter = "Winter")
  value <- unname(labels[tolower(trimws(x))])
  if (anyNA(value)) stop("Season must be Summer or Winter.")
  value
}

check_percent <- function(x, label) {
  if (any(x < 0 | x > 100)) stop(label, " must be between 0 and 100.")
}

env <- read_input(env_file)
grid <- read_input(grid_file)

require_columns(env, c("SampleID", "Season", "Temp", "RH", "Out_T"), env_file)
require_columns(grid, c("Position", "Season", "T", "RH", "HPB", "ppd"), grid_file)

outdoor_rh_cols <- intersect(c("Out_RH", "Out_RH(%)"), names(env))
if (!length(outdoor_rh_cols)) stop("Missing Out_RH or Out_RH(%) in ", env_file)

env$Out_RH <- as_number(env[[outdoor_rh_cols[1]]], outdoor_rh_cols[1])
if (length(outdoor_rh_cols) == 2L) {
  second_rh <- as_number(env[[outdoor_rh_cols[2]]], outdoor_rh_cols[2])
  if (any(abs(env$Out_RH - second_rh) > 1e-6)) {
    stop("Out_RH and Out_RH(%) contain different values.")
  }
}

for (nm in c("Temp", "RH", "Out_T")) {
  env[[nm]] <- as_number(env[[nm]], nm)
}
for (nm in c("T", "RH", "HPB", "ppd")) {
  grid[[nm]] <- as_number(grid[[nm]], nm)
}

check_percent(env$RH, "Measured carriage RH")
check_percent(env$Out_RH, "Outdoor RH")
check_percent(grid$RH, "Target RH")
check_percent(grid$ppd, "PPD")
if (any(grid$HPB < 0)) stop("Predicted HPB relative abundance must be nonnegative.")

env$Season <- season_key(env$Season)
grid$Season <- season_key(grid$Season)

position_map <- c(
  "contact surface" = "Contact surface",
  "touch surface" = "Contact surface",
  "vent" = "Vent"
)
position_key <- gsub("[[:space:]_-]+", " ", tolower(trimws(grid$Position)))
grid$Position <- unname(position_map[position_key])
if (anyNA(grid$Position)) stop("Unrecognized Position value.")

# 3. Aggregate observed air conditions by sampling event ---------------------

ids <- text_key(env$SampleID, "SampleID")
if (anyDuplicated(ids)) stop("Duplicate SampleID in ", env_file)

if ("EventID" %in% names(env)) {
  env$EventID <- text_key(env$EventID, "EventID")
} else if (all(c("Line", "Date", "Time") %in% names(env))) {
  period <- tolower(text_key(env$Time, "Time"))
  if (any(!period %in% c("am", "pm"))) stop("Time must contain am or pm.")
  env$EventID <- paste(
    text_key(env$Line, "Line"), text_key(env$Date, "Date"), period, sep = "_"
  )
} else {
  if (any(!grepl("^[SW][0-9]{4,}$", ids))) {
    stop("Unrecognized SampleID format. Provide an explicit EventID column.")
  }
  env$EventID <- substr(ids, 1, 4)
  for (nm in intersect(c("Season", "Line", "Weekday", "Time"), names(env))) {
    by_event <- split(text_key(env[[nm]], nm), env$EventID)
    inconsistent <- vapply(
      by_event, function(z) length(unique(z)) > 1L, logical(1)
    )
    if (any(inconsistent)) {
      stop("Inferred EventID has inconsistent ", nm, ". Supply an explicit EventID.")
    }
  }
}

events <- aggregate(
  env[c("Temp", "RH", "Out_T", "Out_RH")],
  by = list(Season = env$Season, EventID = env$EventID),
  FUN = mean
)
if (!all(unique(grid$Season) %in% events$Season)) {
  stop("Environmental observations are required for every season in the grid.")
}

# 4. Estimate air-treatment load ---------------------------------------------

humidity_ratio <- function(temperature, rh) {
  saturation <- 0.61121 * exp(
    (18.678 - temperature / 234.5) * temperature / (257.14 + temperature)
  )
  vapor_pressure <- saturation * rh / 100
  if (any(!is.finite(vapor_pressure) | vapor_pressure >= pressure_kPa)) {
    stop("Invalid vapor pressure. Check the temperature, RH, and pressure inputs.")
  }
  0.621945 * vapor_pressure / (pressure_kPa - vapor_pressure)
}

enthalpy <- function(temperature, w) {
  1.006 * temperature + w * (2501 + 1.86 * temperature)
}

specific_volume <- function(temperature, w) {
  0.287042 * (temperature + 273.15) * (1 + 1.607858 * w) / pressure_kPa
}

w_out <- humidity_ratio(events$Out_T, events$Out_RH)
w_return <- humidity_ratio(events$Temp, events$RH)

outdoor_flow <- n_units * outdoor_m3h_per_unit / 3600
return_flow <- n_units * (supply_m3h_per_unit - outdoor_m3h_per_unit) / 3600
m_out <- outdoor_flow / specific_volume(events$Out_T, w_out)
m_return <- return_flow / specific_volume(events$Temp, w_return)

events$m_da <- m_out + m_return
events$w_mix <- (m_out * w_out + m_return * w_return) / events$m_da
events$h_mix <- (
  m_out * enthalpy(events$Out_T, w_out) +
    m_return * enthalpy(events$Temp, w_return)
) / events$m_da
events$T_mix <- (events$h_mix - 2501 * events$w_mix) /
  (1.006 + 1.86 * events$w_mix)

events_by_season <- split(events, events$Season)

load_summary <- function(season, target_T, target_RH) {
  e <- events_by_season[[season]]
  if (season == "Winter") {
    # Winter: sensible heating at the mixed-air humidity ratio.
    load <- e$m_da * (1.006 + 1.86 * e$w_mix) * pmax(target_T - e$T_mix, 0)
  } else {
    # Summer: sensible cooling and dehumidification as needed.
    target_w <- humidity_ratio(target_T, target_RH)
    final_T <- pmin(e$T_mix, target_T)
    final_w <- pmin(e$w_mix, target_w)
    load <- e$m_da * pmax(e$h_mix - enthalpy(final_T, final_w), 0)
  }
  
  # Events receive equal weight within each season.
  c(Energy_mean_kW = mean(load), Energy_min_kW = min(load),
    Energy_max_kW = max(load))
}

condition_key <- paste(
  grid$Season, sprintf("%.17g", grid$T), sprintf("%.17g", grid$RH), sep = "/"
)
unique_conditions <- which(!duplicated(condition_key))
load <- vapply(
  unique_conditions,
  function(i) load_summary(grid$Season[i], grid$T[i], grid$RH[i]),
  FUN.VALUE = c(Energy_mean_kW = 0, Energy_min_kW = 0, Energy_max_kW = 0)
)
load_index <- match(condition_key, condition_key[unique_conditions])
for (nm in rownames(load)) grid[[nm]] <- unname(load[nm, load_index])
if ("Energy" %in% names(grid)) grid$Energy <- grid$Energy_mean_kW
updated_grid <- grid

grid_cols <- c(
  "Position", "Season", "T", "RH", "HPB", "ppd",
  "Energy_min_kW", "Energy_mean_kW", "Energy_max_kW"
)
grid <- unique(grid[grid_cols])
if (anyDuplicated(grid[c("Position", "Season", "T", "RH")])) {
  stop("Conflicting objective values for the same interface and condition.")
}
grid <- grid[order(grid$Position, grid$Season, grid$T, grid$RH), ]
grid$Grid_ID <- seq_len(nrow(grid))

# 5. Define the Pareto and TOPSIS calculations -------------------------------

pareto_flag <- function(x) {
  vapply(seq_len(nrow(x)), function(i) {
    difference <- sweep(x, 2, x[i, ], "-")
    dominates <- rowSums(difference <= tol) == ncol(x) &
      rowSums(difference < -tol) > 0
    !any(dominates)
  }, logical(1))
}

normalize_front <- function(front, full_grid, method) {
  if (method == "Pareto vector") {
    divisor <- sqrt(colSums(front^2))
    divisor[divisor <= tol] <- 1
    normalized <- sweep(front, 2, divisor, "/")
  } else {
    reference <- if (method == "Full-grid min-max") full_grid else front
    lower <- apply(reference, 2, min)
    width <- apply(reference, 2, max) - lower
    width[width <= tol] <- 1
    normalized <- sweep(sweep(front, 2, lower, "-"), 2, width, "/")
  }
  
  # Ideal and anti-ideal points are defined on the Pareto set.
  best <- apply(normalized, 2, min)
  worst <- apply(normalized, 2, max)
  list(
    values = normalized,
    active = (worst - best) > tol,
    best_sq = sweep(normalized, 2, best, "-")^2,
    worst_sq = sweep(normalized, 2, worst, "-")^2
  )
}

rank_front <- function(front, normalized, weights) {
  # Remove constant objectives from the weighted distance.
  weights[!normalized$active] <- 0
  if (sum(weights) > 0) weights <- weights / sum(weights)
  
  d_best <- sqrt(drop(normalized$best_sq %*% weights))
  d_worst <- sqrt(drop(normalized$worst_sq %*% weights))
  denominator <- d_best + d_worst
  score <- rep(1, nrow(front))
  valid <- denominator > tol
  score[valid] <- d_worst[valid] / denominator[valid]
  weighted_cost <- drop(normalized$values %*% weights)
  
  rank_order <- order(
    -score, weighted_cost, front$HPB, front$ppd, front$Energy_mean_kW,
    front$T, front$RH
  )
  list(
    order = rank_order, selected = rank_order[1],
    tied = which(abs(score - max(score)) <= tol),
    score = score, cost = weighted_cost,
    d_best = d_best, d_worst = d_worst, weights = weights
  )
}

# 6. Evaluate the four scenarios and weight sensitivity ----------------------

weight_grid <- expand.grid(i = 0:weight_divisions, j = 0:weight_divisions)
weight_grid <- weight_grid[weight_grid$i + weight_grid$j <= weight_divisions, ]
weight_grid <- weight_grid[order(weight_grid$i, weight_grid$j), ]
weight_grid <- data.frame(
  w_HPB = weight_grid$i / weight_divisions,
  w_PPD = weight_grid$j / weight_divisions,
  w_Load = (weight_divisions - weight_grid$i - weight_grid$j) / weight_divisions,
  Weight_ID = seq_len(nrow(weight_grid))
)
weight_matrix <- as.matrix(weight_grid[weight_cols])
scenario_matrix <- as.matrix(scenarios[weight_cols])
local_indices <- lapply(seq_len(nrow(scenarios)), function(s) {
  difference <- abs(sweep(weight_matrix, 2, scenario_matrix[s, ], "-"))
  which(apply(difference, 1, max) <= local_radius + tol)
})

analyze_group <- function(data) {
  x <- as.matrix(data[objectives])
  data$Pareto <- pareto_flag(x)
  front <- data[data$Pareto, ]
  front_values <- as.matrix(front[objectives])
  
  normalized <- setNames(lapply(methods, function(method) {
    normalize_front(front_values, x, method)
  }), methods)
  
  scenario_fits <- lapply(normalized, function(z) {
    lapply(seq_len(nrow(scenarios)), function(s) {
      rank_front(front, z, scenario_matrix[s, ])
    })
  })
  baseline <- scenario_fits[[baseline_method]]
  baseline_indices <- vapply(baseline, function(fit) fit$selected, integer(1))
  
  rankings <- do.call(rbind, lapply(seq_len(nrow(scenarios)), function(s) {
    fit <- baseline[[s]]
    i <- fit$order
    data.frame(
      front[i, ], Scenario = scenarios$Scenario[s], Rank = seq_along(i),
      TOPSIS_score = fit$score[i], Distance_to_best = fit$d_best[i],
      Distance_to_worst = fit$d_worst[i], Weighted_cost = fit$cost[i],
      N_tied_top = length(fit$tied),
      w_HPB_used = fit$weights[1], w_PPD_used = fit$weights[2],
      w_Load_used = fit$weights[3]
    )
  }))
  
  norm_rows <- vector("list", length(methods))
  global_rows <- vector("list", length(methods))
  local_rows <- vector("list", length(methods))
  
  for (m in seq_along(methods)) {
    method <- methods[m]
    
    norm_rows[[m]] <- do.call(rbind, lapply(seq_len(nrow(scenarios)), function(s) {
      fit <- scenario_fits[[method]][[s]]
      i <- fit$selected
      ref <- baseline_indices[s]
      data.frame(
        front[i, ], Scenario = scenarios$Scenario[s], Normalization = method,
        Baseline_T = front$T[ref], Baseline_RH = front$RH[ref],
        Delta_T = front$T[i] - front$T[ref],
        Delta_RH = front$RH[i] - front$RH[ref],
        Same_selected_point = i == ref,
        Baseline_among_top = ref %in% fit$tied,
        N_tied_top = length(fit$tied), TOPSIS_score = fit$score[i]
      )
    }))
    
    fits <- lapply(seq_len(nrow(weight_grid)), function(i) {
      rank_front(front, normalized[[method]], weight_matrix[i, ])
    })
    selected <- vapply(fits, function(fit) fit$selected, integer(1))
    global_rows[[m]] <- data.frame(
      Position = data$Position[1], Season = data$Season[1],
      Normalization = method, weight_grid,
      front[selected, c("Grid_ID", "T", "RH", "Energy_mean_kW")],
      N_tied_top = vapply(fits, function(fit) length(fit$tied), integer(1))
    )
    
    local_rows[[m]] <- do.call(rbind, lapply(seq_len(nrow(scenarios)), function(s) {
      near <- local_indices[[s]]
      ref <- baseline_indices[s]
      i <- selected[near]
      among_top <- vapply(fits[near], function(fit) ref %in% fit$tied, logical(1))
      data.frame(
        Position = data$Position[1], Season = data$Season[1],
        Scenario = scenarios$Scenario[s], Normalization = method,
        Baseline_T = front$T[ref], Baseline_RH = front$RH[ref],
        N_weights = length(near), N_selected_conditions = length(unique(i)),
        Same_selected_pct = 100 * mean(i == ref),
        Baseline_among_top_pct = 100 * mean(among_top),
        Selected_T_min = min(front$T[i]), Selected_T_max = max(front$T[i]),
        Selected_RH_min = min(front$RH[i]), Selected_RH_max = max(front$RH[i])
      )
    }))
  }
  
  list(
    all_grid = data, front = front, rankings = rankings,
    optimal = rankings[rankings$Rank == 1L, ],
    normalization = do.call(rbind, norm_rows),
    global = do.call(rbind, global_rows),
    local = do.call(rbind, local_rows)
  )
}

groups <- split(grid, interaction(grid$Position, grid$Season, drop = TRUE))
results <- lapply(groups, analyze_group)
collect <- function(name) do.call(rbind, lapply(results, "[[", name))

all_grid <- collect("all_grid")
front <- collect("front")
rankings <- collect("rankings")
optimal <- collect("optimal")
normalization_check <- collect("normalization")
global_weights <- collect("global")
local_stability <- collect("local")

# 7. Export tables -----------------------------------------------------------

group_summary <- do.call(rbind, lapply(results, function(result) {
  data.frame(
    Position = result$all_grid$Position[1],
    Season = result$all_grid$Season[1],
    N_grid = nrow(result$all_grid), N_Pareto = nrow(result$front),
    Pareto_pct = 100 * mean(result$all_grid$Pareto)
  )
}))

frequency_cols <- c("Position", "Season", "Normalization", "Grid_ID", "T", "RH")
winning_frequency <- aggregate(
  list(N_wins = rep(1L, nrow(global_weights))),
  by = global_weights[frequency_cols], FUN = sum
)
frequency_group <- interaction(
  winning_frequency$Position, winning_frequency$Season,
  winning_frequency$Normalization, drop = TRUE
)
winning_frequency$Selected_pct <- 100 * winning_frequency$N_wins /
  ave(winning_frequency$N_wins, frequency_group, FUN = sum)
winning_frequency <- winning_frequency[order(
  winning_frequency$Position, winning_frequency$Season,
  winning_frequency$Normalization, -winning_frequency$N_wins
), ]

front_table <- function(data, type) {
  data.frame(
    Surface_type = data$Position, Season = data$Season, Optimization_type = type,
    Temperature = data$T, Humidity = data$RH, HPBRA = data$HPB, PPD = data$ppd,
    data[c("Energy_mean_kW", "Energy_min_kW", "Energy_max_kW")]
  )
}
remaining <- all_grid[!all_grid$Grid_ID %in% optimal$Grid_ID, ]
pareto_front_table <- rbind(
  front_table(optimal, optimal$Scenario),
  front_table(remaining, ifelse(remaining$Pareto, "Pareto solution", "Dominated solution"))
)

tables <- list(
  All_grid = all_grid,
  Pareto_solutions = front,
  TOPSIS_rankings = rankings,
  Optimal_solutions = optimal,
  Group_summary = group_summary,
  Scenario_weights = scenarios,
  Pareto_front = pareto_front_table,
  Normalization_check = normalization_check,
  Local_weight_stability = local_stability,
  Global_weight_results = global_weights,
  Winning_frequency = winning_frequency
)

if (!dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)) {
  stop("Could not create output directory: ", output_dir)
}
output_dir <- normalizePath(output_dir)

write_table <- function(data, name) {
  write.csv(
    data, file.path(output_dir, paste0(name, ".csv")),
    row.names = FALSE, na = "", fileEncoding = "UTF-8"
  )
}
for (nm in names(tables)) write_table(tables[[nm]], nm)
write_table(updated_grid, "multi_objective_grid_updated")
write_table(events, "Event_air_states")

writexl::write_xlsx(
  tables, file.path(output_dir, "Pareto_TOPSIS_mean_load_and_sensitivity.xlsx")
)

# 8. Plot the selected conditions and weight sensitivity ---------------------

save_plot <- function(plot, filename, width, height) {
  ggsave(
    file.path(output_dir, paste0(filename, ".png")), plot,
    width = width, height = height, dpi = 600, bg = "white"
  )
  ggsave(
    file.path(output_dir, paste0(filename, ".pdf")), plot,
    width = width, height = height, bg = "white"
  )
}

ordered_panels <- function(data) {
  data$Season <- factor(data$Season, levels = season_order)
  data$Position <- factor(data$Position, levels = interface_order)
  if ("Scenario" %in% names(data)) {
    data$Scenario <- factor(data$Scenario, levels = scenarios$Scenario)
  }
  data
}

paper_theme <- theme_bw(base_size = 11) +
  theme(panel.grid.minor = element_blank(), legend.position = "bottom")

optimal_plot <- ordered_panels(optimal)
optimal_plot$Condition <- sprintf("%g °C / %g%%", optimal_plot$T, optimal_plot$RH)

p_optimal <- ggplot(optimal_plot, aes(T, RH, colour = Position)) +
  geom_point(size = 3.5) +
  geom_text(aes(label = Condition), vjust = -1, size = 3, colour = "black") +
  facet_grid(Season + Position ~ Scenario) +
  scale_colour_manual(values = interface_colors, guide = "none") +
  scale_x_continuous(expand = expansion(mult = 0.18, add = 0.4)) +
  scale_y_continuous(expand = expansion(mult = 0.22, add = 1)) +
  labs(x = "Carriage air temperature (°C)", y = "Relative humidity (%)") +
  paper_theme
save_plot(p_optimal, "Optimal_temperature_RH", 11, 8)

local_plot <- ordered_panels(local_stability)
local_plot$Normalization <- factor(local_plot$Normalization, levels = rev(methods))

p_local <- ggplot(local_plot, aes(Scenario, Normalization, fill = Same_selected_pct)) +
  geom_tile(colour = "white", linewidth = 0.7) +
  geom_text(aes(label = sprintf("%.0f%%", Same_selected_pct)), size = 3.4) +
  facet_grid(Season ~ Position) +
  scale_fill_gradient(
    low = "#F7F8FA", high = "#55AFA9", limits = c(0, 100),
    name = "Baseline condition retained (%)"
  ) +
  labs(x = NULL, y = NULL) +
  paper_theme +
  theme(panel.grid = element_blank(), axis.text.x = element_text(angle = 25, hjust = 1))
save_plot(p_local, "Sensitivity_local_weights_and_normalization", 11, 6)

plot_global_weights <- function(variable, legend_label, filename) {
  data <- ordered_panels(global_weights)
  data$Normalization <- factor(data$Normalization, levels = methods)
  
  p <- ggplot(data, aes(w_HPB, w_PPD, fill = .data[[variable]])) +
    geom_tile(width = 0.95 / weight_divisions, height = 0.95 / weight_divisions) +
    facet_grid(Season + Position ~ Normalization) +
    scale_fill_viridis_c(name = legend_label) +
    scale_x_continuous(breaks = seq(0, 1, 0.25)) +
    scale_y_continuous(breaks = seq(0, 1, 0.25)) +
    coord_equal() +
    labs(
      x = "HPBRA weight", y = "PPD weight",
      caption = "Load weight = 1 − HPBRA weight − PPD weight."
    ) +
    paper_theme +
    theme(panel.grid = element_blank())
  save_plot(p, filename, 10, 10)
}

plot_global_weights("T", "Selected T (°C)", "Sensitivity_global_temperature")
plot_global_weights("RH", "Selected RH (%)", "Sensitivity_global_humidity")

# 9. Draw the compact Pareto figure ------------------------------------------

scenario_number <- setNames(seq_len(nrow(scenarios)), scenarios$Scenario)
selected_tags <- split(optimal$Scenario, as.character(optimal$Grid_ID))
selected_tags <- vapply(selected_tags, function(x) {
  paste(sort(unname(scenario_number[x])), collapse = "/")
}, character(1))
front$Selection <- unname(selected_tags[as.character(front$Grid_ID)])

axis_spec <- function(values) {
  limits <- range(values)
  if (diff(limits) == 0) {
    padding <- max(abs(limits[1]) * 0.05, 0.1)
    limits <- limits + c(-padding, padding)
  }
  ticks <- pretty(limits, n = 4)
  limits <- range(ticks)
  list(
    ticks = ticks, limits = limits,
    unit = function(x) (x - limits[1]) / diff(limits)
  )
}

draw_pareto_panel <- function(data, title) {
  sx <- axis_spec(data$HPB)
  sy <- axis_spec(data$ppd)
  sz <- axis_spec(data$Energy_mean_kW)
  
  project <- function(x, y, z) cbind(x + 0.44 * y, z + 0.30 * y)
  segment_3d <- function(x, y, z, colour = "#D9DDE0", width = 0.8) {
    xy <- project(x, y, z)
    segments(xy[1, 1], xy[1, 2], xy[2, 1], xy[2, 2], col = colour, lwd = width)
  }
  
  par(mar = c(0.8, 0.8, 1.8, 0.8))
  plot.new()
  plot.window(xlim = c(-0.30, 1.58), ylim = c(-0.25, 1.37), xaxs = "i", yaxs = "i")
  title(main = title, adj = 0, line = 0.15)
  
  for (x in sx$unit(sx$ticks)) {
    segment_3d(c(x, x), c(0, 1), c(0, 0))
    segment_3d(c(x, x), c(1, 1), c(0, 1))
  }
  for (y in sy$unit(sy$ticks)) {
    segment_3d(c(0, 1), c(y, y), c(0, 0))
    segment_3d(c(0, 0), c(y, y), c(0, 1))
  }
  for (z in sz$unit(sz$ticks)) {
    segment_3d(c(0, 1), c(1, 1), c(z, z))
    segment_3d(c(0, 0), c(0, 1), c(z, z))
  }
  
  axis_colour <- "#54585B"
  segment_3d(c(0, 1), c(0, 0), c(0, 0), axis_colour, 1.4)
  segment_3d(c(1, 1), c(0, 1), c(0, 0), axis_colour, 1.4)
  segment_3d(c(0, 0), c(0, 0), c(0, 1), axis_colour, 1.4)
  
  text(sx$unit(sx$ticks), -0.045, sx$ticks, cex = 0.80)
  py <- project(1, sy$unit(sy$ticks), 0)
  text(py[, 1] + 0.05, py[, 2] - 0.025, sy$ticks, cex = 0.80)
  text(-0.04, sz$unit(sz$ticks), sz$ticks, adj = 1, cex = 0.80)
  text(0.50, -0.145, "Predicted HPBRA (%)", cex = 0.92)
  text(1.40, 0.12, "PPD (%)", srt = 33, cex = 0.92)
  text(-0.21, 0.55, "Mean air-treatment load (kW)", srt = 90, cex = 0.92)
  
  xy <- project(
    sx$unit(data$HPB), sy$unit(data$ppd), sz$unit(data$Energy_mean_kW)
  )
  order_depth <- order(data$ppd, decreasing = TRUE)
  points(
    xy[order_depth, , drop = FALSE], pch = 21, cex = 1.35,
    bg = interface_colors[data$Position[order_depth]], col = "#555555"
  )
  
  selected <- which(!is.na(data$Selection))
  if (length(selected)) {
    points(
      xy[selected, , drop = FALSE], pch = 23, cex = 1.75,
      bg = interface_colors[data$Position[selected]], col = "#252525", lwd = 1.3
    )
    text(
      xy[selected, 1], xy[selected, 2] + 0.044,
      labels = data$Selection[selected], cex = 0.85, font = 2
    )
  }
}

draw_pareto <- function() {
  seasons <- intersect(season_order, unique(front$Season))
  layout(matrix(seq_len(length(seasons) + 1L), ncol = 1),
         heights = c(rep(1, length(seasons)), 0.19))
  
  for (i in seq_along(seasons)) {
    draw_pareto_panel(
      front[front$Season == seasons[i], ],
      sprintf("(%s) %s", letters[i], seasons[i])
    )
  }
  
  par(mar = rep(0, 4))
  plot.new()
  plot.window(c(0, 1), c(0, 1))
  legend(
    0.5, 0.76, xjust = 0.5, yjust = 0.5, horiz = TRUE, bty = "n",
    legend = c(interface_order, "Selected condition"),
    pch = c(21, 21, 23), pt.bg = c(unname(interface_colors), "white"), cex = 0.86
  )
  text(
    0.5, 0.29, paste(seq_len(nrow(scenarios)), scenarios$Scenario, collapse = "   "),
    cex = 0.75
  )
}

save_base_plot <- function(draw, filename, width, height) {
  png(
    file.path(output_dir, paste0(filename, ".png")),
    width = width, height = height, units = "in", res = 600,
    bg = "white", pointsize = 12
  )
  tryCatch(draw(), finally = dev.off())
  
  pdf(
    file.path(output_dir, paste0(filename, ".pdf")),
    width = width, height = height, useDingbats = FALSE, pointsize = 12
  )
  tryCatch(draw(), finally = dev.off())
}

save_base_plot(draw_pareto, "Pareto_3D_Summer_Winter_compact", 7, 10)

if (export_html) {
  interactive_panels <- lapply(intersect(season_order, unique(front$Season)), function(s) {
    data <- front[front$Season == s, ]
    data$Label <- sprintf(
      "%s<br>%s<br>T: %g °C<br>RH: %g%%<br>HPBRA: %.2f%%<br>PPD: %.2f%%<br>Load: %.2f kW",
      s, data$Position, data$T, data$RH, data$HPB, data$ppd, data$Energy_mean_kW
    )
    data$Marker <- ifelse(is.na(data$Selection), "circle", "diamond")
    p <- plotly::plot_ly(
      data, x = ~HPB, y = ~ppd, z = ~Energy_mean_kW,
      color = ~Position, colors = interface_colors, symbol = ~Marker,
      symbols = c("circle", "diamond"), text = ~Label, hoverinfo = "text",
      type = "scatter3d", mode = "markers"
    )
    plotly::layout(p, scene = list(
      xaxis = list(title = "Predicted HPBRA (%)"),
      yaxis = list(title = "PPD (%)"),
      zaxis = list(title = "Mean air-treatment load (kW)")
    ))
  })
  interactive_figure <- plotly::subplot(
    interactive_panels, nrows = length(interactive_panels)
  )
  htmlwidgets::saveWidget(
    interactive_figure,
    file.path(output_dir, "Pareto_3D_Summer_Winter.html"), selfcontained = FALSE
  )
}

# 10. Draw the supplementary sensitivity figure -----------------------------

baseline_local <- local_stability[
  local_stability$Normalization == baseline_method, ]
baseline_local <- ordered_panels(baseline_local)
baseline_local <- baseline_local[order(
  baseline_local$Season, baseline_local$Position, baseline_local$Scenario
), ]
baseline_local$N_same <- round(
  baseline_local$N_weights * baseline_local$Same_selected_pct / 100
)
key_cols <- c("Season", "Position", "Scenario")
row_key <- function(data) paste(data$Season, data$Position, data$Scenario, sep = " / ")

baseline_local$Y <- rev(seq_len(nrow(baseline_local)))
row_labels <- row_key(baseline_local)
normalization_plot <- normalization_check[
  normalization_check$Normalization != baseline_method, ]
row_index <- match(row_key(normalization_plot), row_labels)
normalization_plot$Y <- baseline_local$Y[row_index]
normalization_plot$N_weights <- baseline_local$N_weights[row_index]
normalization_plot$N_same <- baseline_local$N_same[row_index]
normalization_plot$Same_selected_pct <- baseline_local$Same_selected_pct[row_index]
normalization_plot$Method_x <- match(normalization_plot$Normalization, methods[-1])
normalization_plot <- normalization_plot[
  order(-normalization_plot$Y, normalization_plot$Method_x), ]

write_table(normalization_plot[c(
  key_cols, "Baseline_T", "Baseline_RH", "N_weights", "N_same",
  "Same_selected_pct", "Normalization", "T", "RH", "Delta_T", "Delta_RH"
)], "Fig_Sx_TOPSIS_sensitivity_data")

common_y <- function() {
  scale_y_continuous(
    limits = c(0.5, nrow(baseline_local) + 0.5),
    breaks = baseline_local$Y,
    labels = row_labels,
    expand = c(0, 0)
  )
}

sensitivity_theme <- theme_minimal(base_size = 10) +
  theme(
    panel.grid = element_blank(), axis.title = element_blank(),
    axis.ticks = element_blank(), legend.position = "none",
    plot.title = element_text(hjust = 0.5, face = "bold", size = 11),
    axis.text.x = element_text(size = 9)
  )

baseline_local$Text_colour <- ifelse(
  baseline_local$Same_selected_pct >= 72, "white", "#182B37"
)
p_retention <- ggplot(baseline_local, aes(1, Y)) +
  geom_tile(aes(fill = Same_selected_pct), width = 0.90, height = 0.91) +
  geom_text(aes(
    label = sprintf("%.0f%%", Same_selected_pct), colour = Text_colour
  ), size = 3.5) +
  scale_colour_identity() +
  scale_fill_gradient(low = "#F1F6F6", high = "#287F79", limits = c(0, 100)) +
  scale_x_continuous(breaks = 1, labels = "Local weight grid") +
  common_y() +
  labs(title = "(a) Baseline retained") +
  sensitivity_theme

plot_shift <- function(variable, title) {
  data <- normalization_plot
  data$Shift <- data[[variable]]
  data$Shift[abs(data$Shift) < 1e-9] <- 0
  data$Label <- ifelse(
    data$Shift > 0, sprintf("+%g", data$Shift), sprintf("%g", data$Shift)
  )
  max_shift <- max(abs(data$Shift))
  if (max_shift == 0) max_shift <- 1
  
  ggplot(data, aes(Method_x, Y)) +
    geom_tile(aes(fill = Shift), width = 0.94, height = 0.91) +
    geom_text(aes(label = Label), size = 3.5) +
    scale_x_continuous(
      breaks = 1:2, labels = c("Full-grid\nmin–max", "Pareto-set\nvector")
    ) +
    scale_fill_gradient2(
      low = "#78A9D0", mid = "#F8F8F8", high = "#E79A87",
      midpoint = 0, limits = c(-max_shift, max_shift)
    ) +
    common_y() +
    labs(title = title) +
    sensitivity_theme +
    theme(axis.text.y = element_blank())
}

sensitivity_plots <- list(
  p_retention,
  plot_shift("Delta_T", "(b) Temperature shift (°C)"),
  plot_shift("Delta_RH", "(c) RH shift (percentage points)")
)

draw_sensitivity <- function() {
  grobs <- lapply(sensitivity_plots, ggplotGrob)
  shared_heights <- do.call(grid::unit.pmax, lapply(grobs, function(g) g$heights))
  
  grid::grid.newpage()
  grid::pushViewport(grid::viewport(layout = grid::grid.layout(
    1, 3, widths = grid::unit(c(4.5, 2.3, 2.3), "null")
  )))
  for (i in seq_along(grobs)) {
    grobs[[i]]$heights <- shared_heights
    grid::pushViewport(grid::viewport(layout.pos.row = 1, layout.pos.col = i))
    grid::grid.draw(grobs[[i]])
    grid::popViewport()
  }
  grid::popViewport()
}

sensitivity_height <- max(4, 2 + 0.29 * nrow(baseline_local))
save_base_plot(
  draw_sensitivity, "Fig_Sx_TOPSIS_sensitivity",
  width = 11.2, height = sensitivity_height
)

# 11. Record the analysis settings -------------------------------------------

event_counts <- table(events$Season)
writeLines(c(
  paste("Environmental input:", basename(env_file)),
  paste("Optimization grid input:", basename(grid_file)),
  paste("Events used:", paste(names(event_counts), event_counts, collapse = "; ")),
  paste("Weight combinations per normalization:", nrow(weight_grid)),
  paste("Local sensitivity radius:", local_radius),
  paste("Baseline normalization:", baseline_method),
  "Objectives: predicted HPBRA, PPD, and mean air-treatment load per carriage.",
  "Air-treatment load is expressed in kW.",
  "",
  capture.output(sessionInfo())
), file.path(output_dir, "Run_information.txt"))

print(
  optimal[c("Season", "Position", "Scenario", "T", "RH",
            "HPB", "ppd", "Energy_mean_kW", "TOPSIS_score")],
  row.names = FALSE
)
message("Results saved to: ", output_dir)