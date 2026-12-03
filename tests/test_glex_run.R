# Checks experiments/glex_run.R without glex or xgboost. The model is a function of four variables and glex is
# replaced by its definition, computed by brute force: m_S = sum over V in S of (-1)^(|S|-|V|) PD_V, with the
# partial dependence functions PD_V taken over the rows explained. The script must then give the fidelity of
#     mean over the rows z of [ sum_{i<j} f(x_ij, z) - (d - 2) sum_i f(x_i, z) + C(d - 1, 2) f(z) ],
# the mean over the baselines z of the order-two truncation anchored at z (the identity of glex_compare.py).
#
# From the root of the repository:  Rscript tests/test_glex_run.R

suppressPackageStartupMessages(library(data.table))
source(file.path("experiments", "glex_run.R"))          # defines the functions; main() does not run when sourced

f <- function(x) x[, 1] + sin(x[, 2]) + x[, 1] * x[, 3] + 0.5 * x[, 2] * x[, 3] * x[, 4]      # has a term of order three
d <- 4L

partial_dependence <- function(x, S) {
  vapply(seq_len(nrow(x)), function(i) {
    z <- x
    z[, S] <- matrix(x[i, S], nrow(x), length(S), byrow = TRUE)
    mean(f(z))
  }, numeric(1))
}

subsets_of <- function(S, r) utils::combn(length(S), r, FUN = function(idx) S[idx], simplify = FALSE)

brute_force <- function(x, k) {                          # the decomposition up to order k, from its definition
  sets <- unlist(lapply(seq_len(k), function(r) subsets_of(seq_len(d), r)), recursive = FALSE)
  key <- function(S) paste(S, collapse = ",")
  pd <- lapply(sets, function(S) partial_dependence(x, S))
  names(pd) <- vapply(sets, key, character(1))
  pd0 <- mean(f(x))
  m <- lapply(sets, function(S) {
    v <- rep((-1)^length(S) * pd0, nrow(x))
    for (r in seq_along(S)) for (V in subsets_of(S, r)) v <- v + (-1)^(length(S) - r) * pd[[key(V)]]
    v
  })
  names(m) <- vapply(sets, function(S) paste(colnames(x)[S], collapse = ":"), character(1))
  list(m = as.data.table(m), intercept = pd0)
}

# what the script takes from xgboost and glex, replaced
check_packages <- function() invisible(NULL)
load_model <- function(path, names) "the function f"
predict_margin <- function(model, x) f(x)
calls <- 0L
decompose <- function(model, x, max_interaction, method) {
  calls <<- calls + 1L
  c(brute_force(x, if (is.null(max_interaction)) d else max_interaction), list(seconds = 0.01, notes = "a note, with a comma"))
}

# a case on disk, as glex_compare.py --stage export writes it
set.seed(1)
n <- 40L
x <- matrix(round(rnorm(n * d), 3), n, d, dimnames = list(NULL, paste0("x", seq_len(d))))
dir <- file.path(tempdir(), "cases")
out <- file.path(tempdir(), "out")
unlink(c(dir, out), recursive = TRUE)
dir.create(dir)
fwrite(as.data.table(x), file.path(dir, "toy_rows.csv"))
fwrite(data.table(pred = f(x)), file.path(dir, "toy_xgb_seed0_pred.csv"))
writeLines("{}", file.path(dir, "toy_xgb_seed0.json"))
fwrite(data.table(case = "toy_xgb_seed0", dataset = "toy", seed = 0L, task = "regression", d = d, rows = n, max_depth = 3L,
                  trees = 1L, model = "toy_xgb_seed0.json", x = "toy_rows.csv", pred = "toy_xgb_seed0_pred.csv"),
       file.path(dir, "cases.csv"))

main(c("--cases", dir, "--out", out, "--methods", "fastpd,path-dependent"))
res <- fread(file.path(out, "glex_fidelity.csv"))
stopifnot(nrow(res) == 2L, identical(res$method, c("fastpd", "path-dependent")), res$d == d, res$rows == n,
          res$terms == d + choose(d, 2), res$terms_full == 2^d - 1, res$notes == "a note, with a comma")

# the expected truncations, from the mean over the baselines
anchored <- function(xi, order) {                        # mean over the rows z of the truncation anchored at z, at the point xi
  put <- function(S) { z <- x; z[, S] <- matrix(xi[S], n, length(S), byrow = TRUE); f(z) }
  ones <- Reduce(`+`, lapply(seq_len(d), put))
  if (order == 1L) return(mean(ones - (d - 1) * f(x)))
  pairs <- Reduce(`+`, lapply(subsets_of(seq_len(d), 2L), put))
  mean(pairs - (d - 2) * ones + choose(d - 1, 2) * f(x))
}
t1 <- vapply(seq_len(n), function(i) anchored(x[i, ], 1L), numeric(1))
t2 <- vapply(seq_len(n), function(i) anchored(x[i, ], 2L), numeric(1))
p <- f(x)
stopifnot(abs(res$fid1 - fidelity(p, t1)) < 1e-10, abs(res$fid2 - fidelity(p, t2)) < 1e-10,
          res$fid2 < 1 - 1e-6,                            # the term of order three is left out
          res$complete_error < 1e-10, res$full_error < 1e-10, res$pred_error < 1e-12)
rows <- fread(file.path(out, "rows_toy_xgb_seed0_fastpd.csv"))
stopifnot(max(abs(rows$pred - p)) < 1e-12, max(abs(rows$order1 - t1)) < 1e-10, max(abs(rows$order2 - t2)) < 1e-10)

# a second run skips what is done; --test takes the first rows and writes apart
before <- calls
main(c("--cases", dir, "--out", out))
stopifnot(calls == before, nrow(fread(file.path(out, "glex_fidelity.csv"))) == 2L)
main(c("--cases", dir, "--out", out, "--test", "--methods", "fastpd"))
test <- fread(file.path(out, "test", "glex_fidelity.csv"))
stopifnot(nrow(test) == 1L, test$rows == n, nrow(fread(file.path(out, "glex_fidelity.csv"))) == 2L)

cat(sprintf("ok: fidelity at order one %.4f and at order two %.4f, equal to the mean over the baselines; resume and --test work\n",
            res$fid1[1], res$fid2[1]))
