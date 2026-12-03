#!/usr/bin/env Rscript
# glex on the XGBoost models of the paper: fidelity of its decomposition truncated at order two.
#
# glex (Hiabu, Meyer and Wright, 2023; https://github.com/PlantedML/glex) decomposes a tree ensemble into
# components m_S, one per set S of variables. The intercept plus the components of at most k variables is a
# model of order k of the ensemble. This script computes that truncation, for k = 1 and 2, on each model
# exported by `python experiments/glex_compare.py --stage export` (data/glex/), and writes its fidelity (the
# R^2 to the model on the exported rows) and the time glex takes. Afterwards,
# `python experiments/glex_compare.py --summary` compares it with the explanations of the paper.
#
# Needs R >= 4.3 with the packages data.table, xgboost (>= 3.0) and glex (>= 0.6; written against 0.7.0.9000):
#     install.packages(c("data.table", "xgboost"))
#     install.packages("glex", repos = c("https://plantedml.r-universe.dev", "https://cloud.r-project.org"))
#
# From the root of the repository:
#     Rscript experiments/glex_run.R --test       # the first model and 300 rows, to see that everything works
#     Rscript experiments/glex_run.R              # every model; resumable (a finished case is skipped)
# Options: --cases DIR (default data/glex), --out DIR (default results/glex), --datasets a,b, --seeds 0,1,
#          --methods fastpd,path-dependent (weighting methods of glex; these two by default).
#
# For each model and weighting method:
#   1. the model is loaded and its predictions on the exported rows are compared with those of Python (the
#      logit in classification); a difference above 1e-4 stops the case;
#   2. glex(model, x, max_interaction = 2, weighting_method = ...) is timed, on one thread. With "fastpd", the
#      default of glex, the background of the partial dependence functions is x itself; "path-dependent" is
#      the weighting of path-dependent TreeSHAP. Both are described in Liu et al. (2025, arXiv:2410.13448);
#   3. truncation at order k = intercept + the components of at most k variables;
#      fidelity = 1 - mean((prediction - truncation)^2) / variance of the prediction;
#   4. with at most 10 variables glex is also run without max_interaction: the whole decomposition must give
#      back the prediction (column complete_error), and its components of at most two variables must be those
#      of step 2 (column full_error).
# Output: results/glex/glex_fidelity.csv, one row per model and method; results/glex/rows_<case>_<method>.csv,
# the prediction and the two truncations at each row, for seed 0 (the check by definition of glex_compare.py
# reads them); results/glex/session.txt, the versions. With --test everything goes to results/glex/test/.

suppressPackageStartupMessages(library(data.table))

# ---------------------------------------------------------------- pieces without glex
order_of <- function(terms) lengths(strsplit(terms, ":", fixed = TRUE))       # "x1:x2" -> 2

truncation <- function(dec, k) {
  keep <- which(order_of(names(dec$m)) <= k)
  if (length(keep) == 0L) return(rep(dec$intercept, nrow(dec$m)))
  dec$intercept + rowSums(as.matrix(dec$m[, keep, with = FALSE]))
}

fidelity <- function(p, q) 1 - mean((p - q)^2) / mean((p - mean(p))^2)

pkg_version <- function(pkg) tryCatch(as.character(utils::packageVersion(pkg)), error = function(e) NA_character_)

# The root of the repository: the folder that holds experiments/glex_run.R. It is looked for from the folder of
# the script (Rscript) and from the working directory (also when the lines are run in RStudio), going up.
repo_root <- function() {
  starts <- getwd()
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) == 1L) starts <- c(dirname(normalizePath(sub("^--file=", "", file_arg), mustWork = FALSE)), starts)
  for (d in starts) {
    for (up in 0:4) {
      if (file.exists(file.path(d, "experiments", "glex_run.R"))) return(normalizePath(d))
      parent <- dirname(d)
      if (parent == d) break
      d <- parent
    }
  }
  getwd()
}

check_packages <- function() {
  missing <- c("xgboost", "glex")[!vapply(c("xgboost", "glex"), requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing) > 0L) {
    stop("R package", if (length(missing) > 1L) "s", " not installed: ", paste(missing, collapse = ", "), ". In R:\n",
         "  install.packages(c(\"data.table\", \"xgboost\"))\n",
         "  install.packages(\"glex\", repos = c(\"https://plantedml.r-universe.dev\", \"https://cloud.r-project.org\"))",
         call. = FALSE)
  }
}

# ---------------------------------------------------------------- the model (xgboost)
load_model <- function(path, names) {
  model <- xgboost::xgb.load(path)
  have <- tryCatch(xgboost::getinfo(model, "feature_name"), error = function(e) NULL)
  if (is.null(have) || length(have) == 0L) {
    tryCatch(xgboost::setinfo(model, "feature_name", names), error = function(e) NULL)
  } else if (!identical(as.character(have), names)) {
    stop("the variables of the model (", paste(utils::head(have, 3), collapse = ", "), ", ...) are not those of the rows (",
         paste(utils::head(names, 3), collapse = ", "), ", ...)")
  }
  model
}

predict_margin <- function(model, x) as.numeric(predict(model, x, outputmargin = TRUE))

# ---------------------------------------------------------------- the decomposition (glex)
# max_interaction = NULL: every component of the model. Returns the components (one column per term, named
# like "x1:x2"), the intercept, the seconds of the call and what glex said (warnings and messages).
decompose <- function(model, x, max_interaction, method) {
  formal <- names(formals(utils::getS3method("glex", "xgb.Booster", envir = asNamespace("glex"))))
  notes <- character(0)
  keep_notes <- function(expr) withCallingHandlers(
    expr,
    warning = function(w) { notes <<- c(notes, conditionMessage(w)); invokeRestart("muffleWarning") },
    message = function(m) { notes <<- c(notes, conditionMessage(m)); invokeRestart("muffleMessage") })
  t0 <- proc.time()[["elapsed"]]
  if ("weighting_method" %in% formal) {
    g <- keep_notes(glex::glex(model, x, max_interaction = max_interaction, weighting_method = method))
  } else if ("probFunction" %in% formal) {              # glex 0.4 and 0.5: FastPD is the default
    g <- keep_notes(glex::glex(model, x, max_interaction = max_interaction,
                               probFunction = if (method == "fastpd") NULL else method))
  } else {
    stop("this version of glex (", pkg_version("glex"), ") has no weighting method to choose: update glex")
  }
  seconds <- proc.time()[["elapsed"]] - t0
  intercept <- as.numeric(g$intercept)
  if (length(intercept) != 1L) {                        # one value per row that differ in the last digits, or a multiclass model
    if (diff(range(intercept)) > 1e-8 * max(1, max(abs(intercept)))) {
      stop("glex returned ", length(intercept), " different intercepts; one was expected")
    }
    intercept <- mean(intercept)
  }
  list(m = as.data.table(g$m), intercept = intercept, seconds = seconds,
       notes = setdiff(unique(trimws(gsub("[\r\n]+", " ", notes))), c("", grep("Explaining trees", notes, value = TRUE))))
}

# ---------------------------------------------------------------- one model
run_case <- function(case, dir, out, methods, max_rows = NA, done = character(0)) {
  methods <- methods[!paste(case$case, methods) %in% done]
  if (length(methods) == 0L) return(invisible(NULL))
  x <- as.matrix(fread(file.path(dir, case$x)))
  pred <- fread(file.path(dir, case$pred))[[1]]
  stopifnot(nrow(x) == length(pred), ncol(x) == case$d)
  if (!is.na(max_rows) && max_rows < nrow(x)) {
    x <- x[seq_len(max_rows), , drop = FALSE]
    pred <- pred[seq_len(max_rows)]
  }
  model <- load_model(file.path(dir, case$model), colnames(x))
  p <- predict_margin(model, x)
  pred_error <- max(abs(p - pred))
  if (pred_error > 1e-4) {
    stop(sprintf("the predictions of R and of Python differ by up to %.3g: the model was not read as it was written (xgboost %s here)",
                 pred_error, pkg_version("xgboost")))
  }
  for (method in methods) {
    set.seed(case$seed)                                 # glex draws the order of the background rows
    dec <- decompose(model, x, 2L, method)
    t1 <- truncation(dec, 1L)
    t2 <- truncation(dec, 2L)
    extra <- list(complete_error = NA_real_, full_error = NA_real_, seconds_full = NA_real_, terms_full = NA_integer_)
    if (ncol(x) <= 10L) {
      full <- decompose(model, x, NULL, method)
      extra <- list(complete_error = max(abs(full$intercept + rowSums(as.matrix(full$m)) - p)),
                    full_error = max(abs(truncation(full, 2L) - t2)),
                    seconds_full = full$seconds, terms_full = ncol(full$m))
    }
    row <- data.table(case = case$case, dataset = case$dataset, seed = case$seed, method = method,
                      d = ncol(x), rows = nrow(x), fid1 = fidelity(p, t1), fid2 = fidelity(p, t2),
                      seconds = dec$seconds, terms = ncol(dec$m), pred_error = pred_error,
                      complete_error = extra$complete_error, full_error = extra$full_error,
                      seconds_full = extra$seconds_full, terms_full = extra$terms_full,
                      glex = pkg_version("glex"), xgboost = pkg_version("xgboost"),
                      notes = paste(dec$notes, collapse = " | "))
    file <- file.path(out, "glex_fidelity.csv")
    fwrite(row, file, append = file.exists(file))
    if (case$seed == 0) {
      fwrite(data.table(pred = p, order1 = t1, order2 = t2), file.path(out, sprintf("rows_%s_%s.csv", case$case, method)))
    }
    cat(sprintf("%-32s %-15s fidelity at order one %.4f, at order two %.4f   %7.1f s   (%d terms)\n",
                case$case, method, row$fid1, row$fid2, row$seconds, row$terms))
  }
  invisible(NULL)
}

# ---------------------------------------------------------------- every model
main <- function(args) {
  root <- repo_root()
  opt <- list(cases = file.path(root, "data", "glex"), out = file.path(root, "results", "glex"), datasets = NULL, seeds = NULL,
              methods = "fastpd,path-dependent", test = FALSE)
  i <- 1L
  while (i <= length(args)) {
    key <- sub("^--", "", args[i])
    if (key == "test") {
      opt$test <- TRUE
      i <- i + 1L
    } else if (key %in% names(opt) && i < length(args)) {
      opt[[key]] <- args[i + 1L]
      i <- i + 2L
    } else {
      stop("option not understood: ", args[i])
    }
  }
  manifest <- file.path(opt$cases, "cases.csv")
  if (!file.exists(manifest)) {
    stop("no exported models: ", normalizePath(manifest, mustWork = FALSE), " does not exist.\n",
         "  The folder data/glex/ comes in the checkpoint (codigo/harsanyi-ar/data/glex/); git does not keep it\n",
         "  (.gitignore). Copy it into this repository, or write it again from the root of the repository with\n",
         "  python experiments/glex_compare.py --stage export", call. = FALSE)
  }
  check_packages()
  cases <- fread(manifest)
  if (!is.null(opt$datasets)) cases <- cases[cases$dataset %in% strsplit(opt$datasets, ",", fixed = TRUE)[[1]], ]
  if (!is.null(opt$seeds)) cases <- cases[cases$seed %in% as.integer(strsplit(opt$seeds, ",", fixed = TRUE)[[1]]), ]
  methods <- strsplit(opt$methods, ",", fixed = TRUE)[[1]]
  out <- opt$out
  max_rows <- NA
  if (opt$test) {
    cases <- cases[1, ]
    out <- file.path(opt$out, "test")
    max_rows <- 300
    unlink(out, recursive = TRUE)
  }
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  writeLines(c(R.version.string, paste("glex", pkg_version("glex")), paste("xgboost", pkg_version("xgboost")),
               paste("data.table", pkg_version("data.table")), format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")),
             file.path(out, "session.txt"))
  cat(sprintf("glex %s, xgboost %s, %s; %d model%s, methods: %s\n", pkg_version("glex"), pkg_version("xgboost"),
              R.version.string, nrow(cases), if (nrow(cases) == 1L) "" else "s", paste(methods, collapse = ", ")))
  file <- file.path(out, "glex_fidelity.csv")
  done <- if (file.exists(file)) { old <- fread(file); paste(old$case, old$method) } else character(0)
  failed <- character(0)
  for (r in seq_len(nrow(cases))) {
    case <- as.list(cases[r, ])
    tryCatch(run_case(case, opt$cases, out, methods, max_rows, done),
             error = function(e) {
               failed <<- c(failed, case$case)
               cat(sprintf("%-32s FAILED: %s\n", case$case, conditionMessage(e)))
             })
  }
  cat("\n")
  if (file.exists(file)) cat(sprintf("%s written.\n", file))
  if (length(failed) > 0L) {
    cat(sprintf("%d model%s failed: %s\n", length(failed), if (length(failed) == 1L) "" else "s", paste(failed, collapse = ", ")))
    quit(status = 1L)
  }
  cat("Every model done.\n")
  if (opt$test) cat("The test worked: run it again without --test.\n")
}

if (sys.nframe() == 0L) main(commandArgs(trailingOnly = TRUE))
