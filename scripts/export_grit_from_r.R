# Export the bundled `grit` dataset and deterministic golden parity fixtures
# from the installed `sydni` R package (PB-17: main R 4.6.0 user library).

sydni_repo <- "c:/Users/imhoh/GitHub/sydni"
out_csv <- "c:/Users/imhoh/GitHub/sydnipy/src/sydnipy/data/grit.csv"
out_json <- "c:/Users/imhoh/GitHub/sydnipy/tests/fixtures/r_golden.json"

dir.create(dirname(out_csv), recursive = TRUE, showWarnings = FALSE)
dir.create(dirname(out_json), recursive = TRUE, showWarnings = FALSE)

data("grit", package = "sydni")
write.csv(grit, file = out_csv, row.names = FALSE, na = "")
cat("Wrote", out_csv, "with", nrow(grit), "rows and", ncol(grit), "cols\n")

# Golden deterministic fixtures for cross-language parity tests
complete <- stats::na.omit(grit)
sub_items <- c("e1", "e2", "e3", "o1", "o2", "o3")
sub_mat <- as.matrix(complete[1:60, sub_items])

# 1) corpcor::cor.shrink
cor_s <- unclass(unname(as.matrix(corpcor::cor.shrink(sub_mat, verbose = FALSE))))
attributes(cor_s) <- list(dim = dim(cor_s))

# 2) stabilize_correlation_matrix on non-PD matrix
non_pd <- matrix(c(
  1.0, 0.9, 0.9,
  0.9, 1.0, -0.5,
  0.9, -0.5, 1.0
), nrow = 3, byrow = TRUE)
stab <- unname(sydni:::stabilize_correlation_matrix(non_pd, tol = 1e-8))

# 3) normalized_mi_scores on discrete + continuous columns
set.seed(123)
mi_df <- data.frame(
  a = as.integer(complete[1:80, "e1"]),
  b = as.integer(complete[1:80, "e2"]),
  c = as.integer(complete[1:80, "o1"]),
  cont = rnorm(80)
)
nmi_a <- sydni:::normalized_mi_scores("a", mi_df, names(mi_df))

# 4) compute_retention_candidate_n
ret_cases <- list(
  list(n_retained = 60L, prevalence = 0.2, conf = 0.999,
       expected = sydni:::compute_retention_candidate_n(60L, 0.2, 0.999)),
  list(n_retained = 25L, prevalence = 0.5, conf = 0.999,
       expected = sydni:::compute_retention_candidate_n(25L, 0.5, 0.999)),
  list(n_retained = 10L, prevalence = 1.0, conf = 0.999,
       expected = sydni:::compute_retention_candidate_n(10L, 1.0, 0.999))
)

# 5) empirical_quantile_map (type=1 discrete & type=8 continuous)
u_grid <- c(0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
x_int <- as.integer(c(1, 1, 2, 3, 3, 3, 4, 5, 5, 5))
x_cont <- c(1.2, 2.5, 2.9, 4.1, 5.7, 6.0, 8.3, 9.9)
q_int <- sydni:::empirical_quantile_map(u_grid, x_int)
q_cont <- sydni:::empirical_quantile_map(u_grid, x_cont)

# 6) auto shrinkage
auto_shrink_cases <- list(
  list(n_obs = 100, n_retained = 60, expected = sydni:::compute_auto_shrinkage(100, 60)),
  list(n_obs = 150, n_retained = 75, expected = sydni:::compute_auto_shrinkage(150, 75))
)

# 7) shrink_cormat
g_cor <- matrix(c(1, 0.8, 0.8, 1), nrow = 2)
glob_cor <- matrix(c(1, 0.2, 0.2, 1), nrow = 2)
shrunk_cor <- unname(sydni:::shrink_cormat(g_cor, glob_cor, n_group = 15, shrink_const = 30))

# Serialize without extra JSON package dependency if jsonlite missing
if (!requireNamespace("jsonlite", quietly = TRUE)) {
  stop("jsonlite package is required to write r_golden.json")
}
payload <- list(
  sydni_version = as.character(packageVersion("sydni")),
  sub_items = sub_items,
  cor_shrink = cor_s,
  non_pd = unname(non_pd),
  stabilized = stab,
  mi_df = mi_df,
  nmi_a = as.list(nmi_a),
  retention_cases = ret_cases,
  u_grid = u_grid,
  x_int = x_int,
  q_int = q_int,
  x_cont = x_cont,
  q_cont = q_cont,
  auto_shrink_cases = auto_shrink_cases,
  shrunk_cor = shrunk_cor
)
jsonlite::write_json(payload, path = out_json, auto_unbox = TRUE, digits = 14, pretty = TRUE)
cat("Wrote", out_json, "\n")
