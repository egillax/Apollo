# OHDSI/Apollo v2 — Companion R OMOP CDM -> Minimal Parquet Exporter (DatabaseConnector + arrow)
#
# Works on any OHDSI DBMS supported by DatabaseConnector (Databricks, Spark, SQL Server,
# PostgreSQL, Oracle, Redshift, Snowflake, BigQuery, DuckDB, etc.).
#
# Exports only the minimal OMOP CDM v5.3/v5.4/v5.5 columns read by `apollo ingest-omop`
# (and OHDSI/prognos), omitting wide free-text / *_source_value columns.
#
# Usage from R:
#   source("scripts/export_omop_parquet.R")
#   connDetails <- DatabaseConnector::createConnectionDetails(
#     dbms = "spark",
#     connectionString = Sys.getenv("DATABRICKS_JDBC_URL"),
#     user = "token",
#     password = Sys.getenv("DATABRICKS_ACCESS_TOKEN"),
#     pathToDriver = Sys.getenv("DATABASECONNECTOR_JAR_FOLDER")
#   )
#   exportOmopParquet(
#     connectionDetails = connDetails,
#     cdmDatabaseSchema = "catalog.cdm_schema",
#     vocabDatabaseSchema = "catalog.vocab_schema",
#     outDir = "/path/to/omop_parquet",
#     personBuckets = 8L
#   )
#
# Then build Apollo TimelineStore v2 locally with:
#   apollo ingest-omop --db-path /path/to/omop_parquet --out-dir /path/to/store_v2

OMOP_PARQUET_COLUMNS <- list(
  person = c(
    "person_id", "gender_concept_id", "year_of_birth", "month_of_birth",
    "day_of_birth", "birth_datetime", "race_concept_id", "ethnicity_concept_id",
    "care_site_id"
  ),
  observation_period = c(
    "person_id", "observation_period_start_date", "observation_period_end_date"
  ),
  death = c("person_id", "death_date", "death_datetime"),
  visit_occurrence = c(
    "visit_occurrence_id", "person_id", "visit_concept_id",
    "visit_start_date", "visit_start_datetime", "visit_end_date"
  ),
  condition_occurrence = c(
    "person_id", "condition_concept_id", "condition_start_date",
    "condition_start_datetime", "condition_end_date", "visit_occurrence_id"
  ),
  drug_exposure = c(
    "person_id", "drug_concept_id", "drug_exposure_start_date",
    "drug_exposure_start_datetime", "drug_exposure_end_date", "visit_occurrence_id"
  ),
  measurement = c(
    "person_id", "measurement_concept_id", "measurement_date",
    "measurement_datetime", "value_as_number", "unit_concept_id",
    "value_as_concept_id", "range_low", "range_high", "visit_occurrence_id"
  ),
  procedure_occurrence = c(
    "person_id", "procedure_concept_id", "procedure_date",
    "procedure_datetime", "visit_occurrence_id"
  ),
  observation = c(
    "person_id", "observation_concept_id", "observation_date",
    "observation_datetime", "value_as_number", "unit_concept_id",
    "value_as_concept_id", "visit_occurrence_id"
  ),
  device_exposure = c(
    "person_id", "device_concept_id", "device_exposure_start_date",
    "device_exposure_start_datetime", "device_exposure_end_date", "visit_occurrence_id"
  ),
  concept = c(
    "concept_id", "concept_name", "domain_id", "vocabulary_id",
    "concept_class_id", "standard_concept", "invalid_reason"
  ),
  concept_ancestor = c(
    "ancestor_concept_id", "descendant_concept_id",
    "min_levels_of_separation", "max_levels_of_separation"
  )
)

.VOCAB_TABLES <- c("concept", "concept_ancestor")
.PARTITIONABLE_TABLES <- c(
  "condition_occurrence", "drug_exposure", "measurement",
  "procedure_occurrence", "observation", "device_exposure", "visit_occurrence"
)

exportOmopParquet <- function(
    connectionDetails,
    cdmDatabaseSchema,
    outDir,
    vocabDatabaseSchema = cdmDatabaseSchema,
    tables = names(OMOP_PARQUET_COLUMNS),
    personBuckets = 1L,
    compression = "zstd",
    overwrite = FALSE
) {
  stopifnot(
    requireNamespace("DatabaseConnector", quietly = TRUE),
    requireNamespace("SqlRender", quietly = TRUE),
    requireNamespace("arrow", quietly = TRUE),
    requireNamespace("jsonlite", quietly = TRUE)
  )
  personBuckets <- as.integer(personBuckets)
  if (is.na(personBuckets) || personBuckets < 1L) {
    stop("personBuckets must be an integer >= 1")
  }

  dir.create(outDir, recursive = TRUE, showWarnings = FALSE)
  conn <- DatabaseConnector::connect(connectionDetails)
  on.exit(DatabaseConnector::disconnect(conn), add = TRUE)
  dbms <- connectionDetails$dbms

  queryTranslated <- function(sqlTemplate, ...) {
    sql <- SqlRender::render(sqlTemplate, ...)
    sql <- SqlRender::translate(sql, targetDialect = dbms)
    DatabaseConnector::querySql(conn, sql, integer64AsNumeric = FALSE)
  }

  personBounds <- NULL
  if (personBuckets > 1L) {
    b <- queryTranslated(
      "SELECT MIN(person_id) AS lo, MAX(person_id) AS hi FROM @cdm.person WHERE person_id IS NOT NULL;",
      cdm = cdmDatabaseSchema
    )
    if (nrow(b) == 1L && !is.na(b$LO[1]) && !is.na(b$HI[1])) {
      personBounds <- c(as.numeric(b$LO[1]), as.numeric(b$HI[1]))
    }
  }

  manifestTables <- list()
  for (tbl in tables) {
    if (!tbl %in% names(OMOP_PARQUET_COLUMNS)) {
      stop(sprintf("Unsupported OMOP table: %s", tbl))
    }
    tDir <- file.path(outDir, tbl)
    sentinel <- file.path(tDir, "_SUCCESS")
    if (file.exists(sentinel) && !isTRUE(overwrite)) {
      prev <- jsonlite::fromJSON(sentinel)
      manifestTables[[tbl]] <- prev
      message(sprintf("[export SKIP] %s (%s rows)", tbl, format(prev$rows, big.mark = ",")))
      next
    }

    sch <- if (tbl %in% .VOCAB_TABLES) vocabDatabaseSchema else cdmDatabaseSchema
    probe <- tryCatch(
      queryTranslated("SELECT * FROM @sch.@tbl WHERE 1 = 0;", sch = sch, tbl = tbl),
      error = function(e) NULL
    )
    if (is.null(probe)) {
      if (tbl == "person") stop(sprintf("Required table %s.%s not found", sch, tbl))
      message(sprintf("[export MISS] %s not present in %s; skipping", tbl, sch))
      next
    }

    avail <- tolower(names(probe))
    selCols <- intersect(OMOP_PARQUET_COLUMNS[[tbl]], avail)
    if (length(selCols) == 0L) next
    colsSql <- paste(selCols, collapse = ", ")

    dir.create(tDir, recursive = TRUE, showWarnings = FALSE)
    if (isTRUE(overwrite)) {
      unlink(Sys.glob(file.path(tDir, "*.parquet")))
      unlink(sentinel)
    }

    t0 <- proc.time()[["elapsed"]]
    totalRows <- 0L
    useBuckets <- personBuckets > 1L && !is.null(personBounds) &&
      (tbl %in% .PARTITIONABLE_TABLES) && ("person_id" %in% avail)

    if (useBuckets) {
      loId <- personBounds[1]
      hiId <- personBounds[2]
      span <- max(1, ceiling((hiId - loId + 1) / personBuckets))
      for (bIdx in seq_len(personBuckets) - 1L) {
        bLo <- sprintf("%.0f", loId + bIdx * span)
        bHi <- sprintf("%.0f", loId + (bIdx + 1L) * span)
        bSent <- file.path(tDir, sprintf(".bucket_%03d.ok", bIdx))
        if (file.exists(bSent) && !isTRUE(overwrite)) {
          totalRows <- totalRows + as.integer(jsonlite::fromJSON(bSent)$rows)
          next
        }
        whereClause <- if (bIdx == personBuckets - 1L) {
          sprintf("person_id >= %s AND person_id <= %.0f", bLo, hiId)
        } else {
          sprintf("person_id >= %s AND person_id < %s", bLo, bHi)
        }
        df <- queryTranslated(
          "SELECT @cols FROM @sch.@tbl WHERE @where;",
          cols = colsSql, sch = sch, tbl = tbl, where = whereClause
        )
        names(df) <- tolower(names(df))
        if (nrow(df) > 0L) {
          outFp <- file.path(tDir, sprintf("b%03d_part_00000.parquet", bIdx))
          tmpFp <- file.path(tDir, sprintf(".b%03d_part_00000.parquet.tmp", bIdx))
          arrow::write_parquet(df, tmpFp, compression = compression)
          file.rename(tmpFp, outFp)
        }
        jsonlite::write_json(list(bucket = bIdx, rows = nrow(df)), bSent, auto_unbox = TRUE)
        totalRows <- totalRows + nrow(df)
      }
    } else {
      df <- queryTranslated(
        "SELECT @cols FROM @sch.@tbl;",
        cols = colsSql, sch = sch, tbl = tbl
      )
      names(df) <- tolower(names(df))
      if (nrow(df) > 0L) {
        outFp <- file.path(tDir, "part_00000.parquet")
        tmpFp <- file.path(tDir, ".part_00000.parquet.tmp")
        arrow::write_parquet(df, tmpFp, compression = compression)
        file.rename(tmpFp, outFp)
      }
      totalRows <- nrow(df)
    }

    elapsed <- round(proc.time()[["elapsed"]] - t0, 2)
    rec <- list(table = tbl, rows = totalRows, columns = selCols, elapsed_s = elapsed)
    jsonlite::write_json(rec, sentinel, auto_unbox = TRUE, pretty = TRUE)
    manifestTables[[tbl]] <- rec
    message(sprintf(
      "[export DONE] %-22s | rows=%12s | cols=%2d | %.1fs",
      tbl, format(totalRows, big.mark = ","), length(selCols), elapsed
    ))
  }

  manifestPath <- file.path(outDir, "export_manifest.json")
  jsonlite::write_json(
    list(
      format = "apollo_omop_parquet_v1",
      dbms = dbms,
      cdm_schema = cdmDatabaseSchema,
      vocab_schema = vocabDatabaseSchema,
      tables = manifestTables
    ),
    manifestPath,
    auto_unbox = TRUE,
    pretty = TRUE
  )
  invisible(manifestPath)
}
