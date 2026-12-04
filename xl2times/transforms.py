import functools
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import reduce
from itertools import groupby
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger
from more_itertools import locate
from pandas.core.frame import DataFrame
from tqdm import tqdm

from . import utils
from .datatypes import (
    ATTRIBUTE_SETS,
    Config,
    DataModule,
    EmbeddedXlTable,
    Tag,
    TimesModel,
)
from .utils import max_workers, worker_count

csets_ordered_for_pcg = ["DEM", "MAT", "NRG", "ENV", "FIN"]
default_pcg_suffixes = [
    cset + io for cset in csets_ordered_for_pcg for io in ["I", "O"]
]

attr_prop = {
    "COM_LIM": "limtype",
    "COM_TSL": "ctslvl",
    "COM_TYPE": "ctype",
    "PRC_PCG": "primarycg",
    "PRC_TSL": "tslvl",
    "PRC_VINT": "vintage",
}

process_map = {
    "pset_pn": "processes_by_name",
    "pset_pd": "processes_by_desc",
    "pset_set": "processes_by_sets",
    "pset_ci": "processes_by_comm_in",
    "pset_co": "processes_by_comm_out",
}

commodity_map = {
    "cset_cn": "commodities_by_name",
    "cset_cd": "commodities_by_desc",
    "cset_set": "commodities_by_sets",
}

dm_cols = {"source_filename", "module_type", "submodule", "module_name"}


def remove_comment_rows(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Remove comment rows from all the tables.

    Assumes table dataframes are not empty.
    """
    result = []

    for table in tables:
        tag = Tag(table.tag)
        if tag in config.row_comment_chars:
            table.dataframe = _remove_df_comment_rows(
                table.dataframe, config.row_comment_chars[tag]
            )
            # Keep the table if it stays not empty
            if not table.dataframe.empty:
                result.append(table)
            else:
                continue
        else:
            result.append(table)

    return result


def _remove_df_comment_rows(
    df: DataFrame,
    comment_chars: dict[str, list],
) -> DataFrame:
    """Delete rows with cells starting with symbols indicating a comment row in any
    column, and return the new DataFrame. Comment row symbols are column name
    dependant and are passed as an additional argument.

    Parameters
    ----------
    df
        Dataframe.
    comment_chars
        Dictionary where keys are column names and values are lists of valid comment symbols

    Returns
    -------
    DataFrame
        Data frame without comment rows.
    """
    comment_rows = set()

    for colname in df.columns:
        if colname in comment_chars:
            comment_rows.update(
                locate(
                    df[colname],
                    lambda cell: isinstance(cell, str)
                    and (cell.startswith(tuple(comment_chars[colname]))),
                )
            )

    return df.drop(index=list(comment_rows)).reset_index(drop=True)


def remove_comment_cols(table: EmbeddedXlTable) -> EmbeddedXlTable:
    """Return a modified copy of 'table' where columns with labels starting with '*'
    have been deleted. Assumes that any leading spaces in the original input table have
    been removed.

    Parameters
    ----------
    table
        Table object in EmbeddedXlTable format.

    Returns
    -------
    EmbeddedXlTable
        Table object in EmbeddedXlTable format without comment columns.
    """
    if table.dataframe.size == 0:
        return table

    comment_cols = [
        colname
        for colname in table.dataframe.columns
        if isinstance(colname, str) and colname.startswith("*")
    ]
    # Drop comment columns and any resulting empty rows
    df = table.dataframe.drop(comment_cols, axis=1).dropna(axis=0, how="all")
    df = df.reset_index(drop=True)
    return replace(table, dataframe=df)


def remove_exreg_cols(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Remove external region columns from all the tables except tradelinks."""
    external_regions = model.external_regions

    def remove_table_exreg_cols(
        table: EmbeddedXlTable,
    ) -> EmbeddedXlTable:
        """
        Return a modified copy of 'table' where columns that are external regions
        have been removed.
        """
        exreg_cols = [
            colname
            for colname in table.dataframe.columns
            if colname.upper() in external_regions
        ]

        if exreg_cols:
            df = table.dataframe.drop(exreg_cols, axis=1)
            return replace(table, dataframe=df)

        else:
            return table

    # Do not do anything if external_reagions is empty
    if not external_regions:
        return tables
    # Otherwise remove external region column from the relevant tables
    else:
        return [
            remove_table_exreg_cols(t) if t.tag != Tag.tradelinks else t for t in tables
        ]


def remove_tables_with_formulas(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Return a modified copy of 'tables' where tables with formulas (as identified by
    an initial '=') have deleted from the list.

    Parameters
    ----------
    config

    tables
        List of tables in EmbeddedXlTable format.
    model


    Returns
    -------
    list[EmbeddedXlTable]
        List of tables in EmbeddedXlTable format without any formulas.
    """

    def is_formula(s):
        return isinstance(s, str) and len(s) > 0 and s[0] == "="

    def has_formulas(table):
        # "=2006" in Val_Cond/Attrib_Cond is a condition, not a formula
        df = table.dataframe.drop(columns=["val_cond", "attrib_cond"], errors="ignore")
        has = df.map(is_formula).any(axis=None)
        if has:
            logger.warning(
                f"Excluding table {table.tag} because it has formulas"
                f" ({table.filename}, {table.sheetname}, {table.range})"
            )
        return has

    return [table for table in tables if not has_formulas(table)]


def validate_input_tables(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Perform some basic validation (tag names are valid, no duplicate column labels),
    and remove empty tables (for recognized tags).
    """

    def discard(table):
        if table.tag in config.discard_if_empty:
            return table.dataframe.empty
        elif table.tag == Tag.unitconversion:
            logger.info("Dropping ~UNITCONVERSION table")
            return True
        else:
            return False

    result = []
    for table in tables:
        if not Tag.has_tag(table.tag):
            logger.warning(f"Dropping table with unrecognized tag {table.tag}")
            continue
        if discard(table):
            continue
        # Check for duplicate columns:
        seen = set()
        dupes = [x for x in table.dataframe.columns if x in seen or seen.add(x)]
        if len(dupes) > 0:
            logger.warning(
                f"Duplicate columns in {table.range}, {table.sheetname},"
                f" {table.filename}: {','.join(dupes)}"
            )
        result.append(table)
    return result


def revalidate_input_tables(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Perform further validation of input tables:
    - remove tables without required columns;
    - remove any row with missing values in any of the required columns;
    - add any column expected for processing downstream;
    - forward fill values in columns as specified in the config.
    """
    result = []
    for table in tables:
        tag = Tag(table.tag)
        # Replace empty strings with NA
        df = table.dataframe.replace("", pd.NA)
        # Drop columns that are all NA
        df = df.dropna(axis=1, how="all", ignore_index=True)
        required_cols = config.required_columns[tag]
        if required_cols:
            # Drop table if any column in required columns is missing
            missing_cols = required_cols.difference(df.columns)
            if missing_cols:
                logger.warning(
                    f"Dropping {tag.value} table withing range {table.range} on sheet {table.sheetname}"
                    f" in file {table.filename} due to missing required columns: {missing_cols}"
                )
                # Discard the table
                continue
            # Drop any rows with missing values in required columns
            df = df.dropna(
                subset=list(required_cols), axis=0, how="any", ignore_index=True
            )

        # Add columns in config.add_columns if missing
        add_columns = config.add_columns[tag]
        if add_columns and not add_columns.issubset(df.columns):
            cols_to_add = add_columns.difference(df.columns)
            for col in cols_to_add:
                df[col] = pd.NA
        # Forwards fill values in columns
        ff_cols = config.forward_fill_cols[tag].intersection(df.columns)
        for col in ff_cols:
            df[col] = df[col].ffill()
        # Append table to the list if reached this far
        result.append(replace(table, dataframe=df))

    return result


tag_aliases = {"~TFM_UPD-N": "~TFM_UPD"}


def normalize_tags_columns(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Normalize (uppercase) tags and (lowercase) column names.

    Parameters
    ----------
    config

    tables
        List of tables in EmbeddedXlTable format.
    model


    Returns
    -------
    list[EmbeddedXlTable]
        List of tables in EmbeddedXlTable format with normalzed values.
    """

    def normalize(table: EmbeddedXlTable) -> EmbeddedXlTable:
        # Only uppercase upto ':', the rest can be non-uppercase values like regions
        parts = table.tag.split(":")
        # assert len(parts) <= 2
        newtag = parts[0].upper()
        # Veda's ~TFM_UPD-N updates existing records like ~TFM_UPD
        newtag = tag_aliases.get(newtag, newtag)
        defaults = parts[1].strip() if len(parts) > 1 else None

        df = table.dataframe
        # Strip leading and trailing whitespaces from column names
        df.columns = df.columns.str.strip()
        # A cell holding only spaces is empty, as in Veda (" " would otherwise win over the value below it)
        df = df.map(lambda x: pd.NA if isinstance(x, str) and not x.strip() else x)

        col_name_map = {x: x.lower() for x in df.columns}
        df = df.rename(columns=col_name_map)

        return replace(table, tag=newtag, dataframe=df, defaults=defaults)

    return [normalize(table) for table in tables]


def normalize_column_aliases(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    for table in tables:
        tag = Tag(table.tag)
        if tag in config.column_aliases:
            table.dataframe = table.dataframe.rename(
                columns=config.column_aliases[tag], errors="ignore"
            )
        else:
            logger.info(f"WARNING: could not find {tag.value} in config.column_aliases")
        if len(set(table.dataframe.columns)) > len(table.dataframe.columns):
            raise ValueError(
                f"Table has duplicate column names (after normalization): {table}"
            )
    return tables


def include_tables_source(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Add a column specifying source filename to every table."""

    def include_table_source(table: EmbeddedXlTable):
        df = table.dataframe
        df["source_filename"] = Path(table.filename).stem
        df["module_type"] = DataModule.module_type(table.filename)
        df["submodule"] = DataModule.submodule(table.filename)
        df["module_name"] = DataModule.module_name(table.filename)
        return replace(table, dataframe=df)

    return [include_table_source(table) for table in tables]


def merge_tables(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Merge all tables in 'tables' with the same table tag. Return a dictionary
    linking each table tag with its merged table or populate TimesModel class.

    Parameters
    ----------
    config

    tables
        List of tables in EmbeddedXlTable format.
    model


    Returns
    -------
    dict[str,DataFrame]
        Dictionary associating a given table tag with its merged table.
    """
    result = {}

    for key, value in groupby(sorted(tables, key=lambda t: t.tag), lambda t: t.tag):
        group = list(value)

        if len(group) == 0:
            continue

        df = pd.concat([table.dataframe for table in group], ignore_index=True)
        result[key] = df

        match key:
            case Tag.fi_process:
                # Veda's spellings of the TIMES process sets: .PRE. and .DMD. (dotted, as in JRC-EU-TIMES), and the
                # storage kinds STGTSS / STGIPS, which are storage processes (STG) for TIMES
                df["sets"] = (
                    df["sets"].astype("string").str.strip().str.strip(".")
                    .replace({"STGTSS": "STG", "STGIPS": "STG", "stgtss": "STG", "stgips": "STG"})
                )
                # TODO: Find a better place for this (both info and processing)
                times_prc_sets = set(config.times_sets["PRC_GRP"])
                # Index of rows with TIMES process sets
                index = df["sets"].str.upper().isin(times_prc_sets)
                # Print a warning if non-TIMES sets are present
                if not all(index):
                    for _, row in df[~index].iterrows():
                        region, sets, process = row[["region", "sets", "process"]]
                        logger.warning(
                            f"Unknown process set {sets} specified for process {process}"
                            f" in region {region}. The record will be dropped."
                        )
                # Exclude records with non-TIMES sets
                model.processes = df.loc[index]
            case Tag.fi_comm:
                model.commodities = df
            case _:
                result[key] = df

    return result


def apply_tag_specified_defaults(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    return [utils.apply_composite_tag(t) for t in tables]


def _harmonise_attributes(df: DataFrame, mapping: dict[str, set[str]]) -> DataFrame:
    """Harmonise attributes in the dataframe. Includes:
    - Capitalising all attributes, unless column type float.
    - Handling attributes containing tilde, such as 'ACT_COST~2030'.
    """
    # Do nothing if there is no attribute column
    if "attribute" not in df.columns:
        return df
    # Capitalise all attributes, unless column type
    if df["attribute"].dtype != float:
        df["attribute"] = df["attribute"].str.upper()

    # Handle Attribute containing tilde, such as 'ACT_COST~2030'
    index = df["attribute"].str.contains("~", na=False)
    if any(index):
        for attr in set(df["attribute"][index]):
            i = index & (df["attribute"] == attr)
            parts = [part.strip() for part in attr.split("~")]
            for value in parts:
                colname, typed_value = _get_colname(value, mapping)
                if colname is None:
                    df.loc[i, "attribute"] = typed_value
                else:
                    if colname not in df.columns:
                        df[colname] = pd.NA
                    df.loc[i, colname] = typed_value
    return df


def _custom_melt(dataframe: DataFrame, data_columns: list[str]) -> DataFrame:
    """Custom melt function that handles the case where data columns are not of the same type."""
    df, attribute_suffix = utils.explode(dataframe, data_columns)
    # Append the data column name to the Attribute column values
    if "attribute" not in df.columns:
        df["attribute"] = pd.NA
    i = df["attribute"].notna()
    df.loc[i, "attribute"] = df.loc[i, "attribute"] + "~" + attribute_suffix[i]
    i = df["attribute"].isna()
    df.loc[i, "attribute"] = attribute_suffix[i]
    return df


def process_flexible_import_tables(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Attempt to process all flexible import tables in 'tables'.

    The processing includes:

    - Checking that the table is indeed a flexible import table. If not, return it unmodified.
    - Removing, adding and renaming columns as needed.
    - Populating index columns.
    - Handing Attribute column and Other Indexes.

    See https://iea-etsap.org/docs/Documentation_for_the_TIMES_Model-Part-IV_October-2016.pdf from p16.

    Parameters
    ----------
    config

    tables
        List of tables in EmbeddedXlTable format.
    model


    Returns
    -------
    list[EmbeddedXlTable]
        List of tables in EmbeddedXlTable format with all FI_T processed.
    """
    # Get a list of allowed values for each category.
    # TODO: update this dictionary
    legal_values = {
        "limtype": set(config.times_sets["LIM"]),
        "timeslice": set(model.ts_tslvl["tslvl"]).union(model.ts_tslvl["ts"]),
        "commodity": set(utils.merge_columns(tables, Tag.fi_comm, "commodity")),
        "region": model.internal_regions,
        "currency": utils.single_column(tables, Tag.currencies, "currency"),
        "other_indexes": set(config.times_sets["IN_OUT"])
        .union(config.times_sets["IMPEXP"])
        .union(default_pcg_suffixes),
    }

    attributes = config.all_attributes.union(config.attr_aliases)

    def process_flexible_import_table(
        table: EmbeddedXlTable,
    ) -> EmbeddedXlTable:
        # Make sure it's a flexible import table, and return the table untouched if not
        if not table.tag == Tag.fi_t:
            return table

        # Rename, add and remove specific columns if the circumstances are right
        df = table.dataframe

        # Tag column no longer used to identify data columns
        # https://veda-documentation.readthedocs.io/en/latest/pages/introduction.html#veda2-0-enhanced-features

        index_columns = config.known_columns[Tag.fi_t].intersection(df.columns)
        # This takes care of the case where the table has repeated column names
        # There can be aliases in between the columns, so it should probably stay this way
        data_columns = [col for col in df.columns if col not in index_columns]
        # Check if all data columns are years or attributes
        is_all_year = all([is_year(col) for col in data_columns])
        is_all_attr = all(
            [col.split("~")[0].upper() in attributes for col in data_columns]
        )
        # Convert dataframe to the long format
        if data_columns:
            if is_all_attr and "attribute" not in df.columns:
                df = pd.melt(
                    df,
                    id_vars=list(index_columns),
                    var_name="attribute",
                    value_name="value",
                    ignore_index=False,
                )
            elif is_all_year and "year" not in df.columns:
                df = pd.melt(
                    df,
                    id_vars=list(index_columns),
                    var_name="year",
                    value_name="value",
                    ignore_index=False,
                )
            else:
                df = _custom_melt(df, data_columns)

        # Harmonise attributes
        df = _harmonise_attributes(df, legal_values)
        df = df.reset_index(drop=True)
        # The rows below will be dropped later on when the topology info is stored.
        if "value" not in df.columns:
            df["value"] = pd.NA

        return replace(table, dataframe=df)

    return [process_flexible_import_table(t) for t in tables]


def _get_colname(value, legal_values):
    """Return the value in the desired format along with the associated category (if any)."""
    if value.isdigit():
        return "year", int(value)
    for name, values in legal_values.items():
        if value.upper() in values:
            return name, value.upper()
    return None, value


def process_user_constraint_tables(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Process all user constraint tables in 'tables'.

    The processing includes:

    - Removing, adding and renaming columns as needed.
    - Populating index columns.
    - Handing Attribute column and wildcards.

    See https://iea-etsap.org/docs/Documentation_for_the_TIMES_Model-Part-IV_October-2016.pdf from p16.

    Parameters
    ----------
    config

    tables
        List of tables in EmbeddedXlTable format.
    model


    Returns
    -------
    list[EmbeddedXlTable]
        List of tables in EmbeddedXlTable format with all FI_T processed.
    """
    legal_values = {
        "attribute": {attr for attr in config.all_attributes if attr.startswith("uc")},
        "region": model.internal_regions.union({"allregions".upper()}),
        "commodity": set(utils.merge_columns(tables, Tag.fi_comm, "commodity")),
        "timeslice": set(model.ts_tslvl["tslvl"]),
        "limtype": set(config.times_sets["LIM"]),
        "side": set(config.times_sets["SIDE"]),
    }

    def process_user_constraint_table(
        table: EmbeddedXlTable,
    ) -> EmbeddedXlTable:
        # See https://iea-etsap.org/docs/Documentation_for_the_TIMES_Model-Part-IV_October-2016.pdf from p16

        if not table.tag == Tag.uc_t:
            return table

        df = table.dataframe
        uc_sets = table.uc_sets

        # TODO: Handle pseudo-attributes in a more general way
        known_columns = config.known_columns[Tag.uc_t].difference(
            {"uc_attr", "allregions"}
        )
        data_columns = [x for x in df.columns if x not in known_columns]

        # Convert dataframe to the long format
        df = _custom_melt(df, data_columns)
        # Harmonize attributes
        df = _harmonise_attributes(df, legal_values)
        # Remove allregions from region column, so it can be filled in later
        i = df["region"].str.lower() == "allregions"
        df.loc[i, "region"] = pd.NA
        # Apply any general region specification if present
        regions_list = {"R_E", "R_S"}.intersection(uc_sets.keys())
        [regions_list] = regions_list if regions_list else {None}
        if regions_list:
            regions = uc_sets[regions_list]
            # Only expand regions if specified regions list is not allregions or empty
            if regions.lower() not in ["allregions", ""]:
                # Only include valid model region names
                regions = model.internal_regions.intersection(
                    set(regions.upper().split(","))
                )
                regions = ",".join(regions)
                i_allregions = df["region"].isna()
                df.loc[i_allregions, "region"] = regions
        df = df.reset_index(drop=True)

        return replace(table, dataframe=df)

    return [process_user_constraint_table(t) for t in tables]


def generate_uc_properties(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Generate a dataframe containing User Constraint properties."""
    uc_tables = [table for table in tables if table.tag == Tag.uc_t]
    columns = [
        "uc_n",
        "description",
        "region",
        "region_action",
        "period_action",
        "timeslice_action",
        "uc_attr",
        "group_type",
        "side",
    ]
    user_constraints = pd.DataFrame(columns=columns)
    # Create df_list to hold DataFrames that will be concatenated later on
    df_list = list()
    cols = {"uc_n", "region", "description"}
    for uc_table in uc_tables:
        uc_df = uc_table.dataframe
        # DataFrame with unique UC names and descriptions if they exist:
        df = (
            uc_df.loc[:, list(cols.intersection(uc_df.columns))]
            .groupby(["uc_n", "region"], sort=False)
            .first()
        )
        df = df.reset_index()
        # Add info on how regions, periods and timeslices should be treated by the UCs
        for key in uc_table.uc_sets.keys():
            if key.startswith("R_"):
                df["region_action"] = key
            elif key.startswith("T_"):
                df["period_action"] = key
            elif key.startswith("TS_"):
                df["timeslice_action"] = key
        # Supplement with UC_ATTR if present
        index = uc_df["attribute"] == "UC_ATTR"
        if any(index):
            uc_attr_rows = uc_df.loc[index, ["uc_n", "region", "value", "side"]]
            # uc_attr is expected as column name
            uc_attr_rows = (
                uc_attr_rows.rename(columns={"value": "uc_attr"})
                .dropna()
                .drop_duplicates()
            )
            df = pd.merge(df, uc_attr_rows, on=["uc_n", "region"], how="left")
            # Remove UC_ATTR records from the original dataframe
            uc_table.dataframe = uc_df[~index].reset_index(drop=True)

        df_list.append(df)
    # Do further processing if df_list is not empty
    if df_list:
        # Create a single DataFrame with all UCs
        user_constraints = pd.concat(df_list).reset_index(drop=True)

        # Use name to populate description if it is missing
        index = user_constraints["description"].isna()
        if any(index):
            user_constraints.loc[index, ["description"]] = user_constraints["uc_n"][
                index
            ]
        # Handle uc_attr
        index = (
            user_constraints["uc_attr"].notna()
            if "uc_attr" in user_constraints.columns
            else list()
        )
        # Unpack uc_attr if not all the values in the column are na
        if any(index):
            # Handle semicolon-separated values
            i_pairs = index & user_constraints["uc_attr"].str.contains(";")
            if any(i_pairs):
                user_constraints.loc[i_pairs, "uc_attr"] = user_constraints[
                    i_pairs
                ].apply(
                    lambda row: row["uc_attr"].strip().split(";"),
                    axis=1,
                )
                user_constraints = user_constraints.explode(
                    "uc_attr", ignore_index=True
                )
                # Update index
                index = user_constraints["uc_attr"].notna()
            # Extend UC_NAME set with timeslice levels
            extended_uc_names = set(
                config.times_sets["UC_NAME"] + config.times_sets["TSLVL"]
            )
            uc_group_types = set(config.times_sets["UC_GRPTYPE"])

            def process_uc_attr(pair_str):
                items = [s.strip().upper() for s in pair_str.split(",")]
                group_types = [s for s in items if s in uc_group_types]
                uc_names = [s for s in items if s in extended_uc_names]
                if (
                    len(group_types) > 1
                    or len(uc_names) > 1
                    or len(group_types) + len(uc_names) != len(items)
                ):
                    raise ValueError(
                        f"uc_attr column value expected to be a pair (UC_GRPTYPE, UC_NAME/TSLVL) but got {pair_str}"
                    )
                return next(iter(group_types), None), next(iter(uc_names), None)

            group_types, uc_attrs = zip(
                *map(process_uc_attr, user_constraints.loc[index, "uc_attr"])
            )
            user_constraints.loc[index, "group_type"] = group_types
            user_constraints.loc[index, "uc_attr"] = uc_attrs
        # TODO: Can this (until user_constraints.explode) become a utility function?
        # Handle allregions by substituting it with a list of internal regions
        index = user_constraints["region"].str.lower() == "allregions"
        if any(index):
            user_constraints.loc[index, ["region"]] = ",".join(model.internal_regions)

        # Handle comma-separated regions
        index = user_constraints["region"].str.contains(",")
        if any(index):
            user_constraints.loc[index, "region"] = user_constraints[index].apply(
                lambda row: [
                    region
                    for region in row["region"].split(",")
                    if region in model.internal_regions
                ],
                axis=1,
            )
        # Explode regions
        user_constraints = user_constraints.explode("region", ignore_index=True)

    model.user_constraints = user_constraints.rename(
        columns={"uc_n": "name", "uc_attr": "uc_param"}
    )

    return tables


def fill_in_column_defaults(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Fill-in defaults specified by column. Also populate region column if the value
    is dependent on the file path. A column should be existing for the defaults to be applied.

    Parameters
    ----------
    config

    tables
        List of tables in EmbeddedXlTable format.
    model


    Returns
    -------
    list[EmbeddedXlTable]
        List of tables in EmbeddedXlTable format with empty values filled in.
    """
    # The default regions for VT_* files is given by ~BookRegions_Map:
    vt_regions = defaultdict(list)
    brm = utils.single_table(tables, Tag.book_regions_map).dataframe
    if "bookname" in brm.columns:
        brm = brm.assign(bookname=brm["bookname"].ffill())
    for _, row in brm.iterrows():
        if row["region"] in model.internal_regions:
            vt_regions[str(row["bookname"]).upper()].append(row["region"])

    def fill_in_column_defaults_table(table: EmbeddedXlTable):
        df, tag, filename = (table.dataframe, table.tag, table.filename)
        module_type = DataModule.module_type(filename)
        default_values = config.column_default_value.get(Tag(tag), {})

        for colname in df.columns:
            # Get the default value for the column if it exists
            col_default_value = default_values.get(colname)
            if col_default_value is not None:
                # Apply default values to cells that are empty
                df[colname] = df[colname].fillna(col_default_value)
            elif colname == "region":
                isna = df[colname].isna()
                # Region dimension is not supported in subres in fi_t and fi_process tables
                if (
                    module_type == "subres"
                    and tag in {Tag.fi_t, Tag.fi_process, Tag.fi_comm}
                    and any(~isna)
                ):
                    logger.warning(
                        f"Unsupported dimension. Encountered region specification in file {filename}, "
                        f"on sheet {table.sheetname}, within range {table.range}. It will be reset."
                    )
                    isna = pd.Series(True, index=df.index)
                # Use BookRegions_Map to fill VT_* files, and all regions for other files
                matches = (
                    re.search(r"VT_([A-Za-z0-9]+)_", Path(filename).stem)
                    if module_type == "base"
                    else None
                )
                if matches is not None:
                    book = matches.group(1).upper()            # the map's book names are upper-cased by now
                    if book in vt_regions:
                        df.loc[isna, [colname]] = ",".join(vt_regions[book])
                    else:
                        logger.warning(f"book name {book} not in BookRegions_Map (it has {sorted(vt_regions)})")
                else:
                    df.loc[isna, [colname]] = ",".join(model.internal_regions)
        return replace(table, dataframe=df)

    return [fill_in_column_defaults_table(t) for t in tables]


def _has_comma(s) -> bool:
    return isinstance(s, str) and "," in s


def _split_by_commas(s):
    if _has_comma(s):
        return [x.strip() for x in s.split(",")]
    else:
        return s


def expand_rows(
    query_columns: set[str], lists_columns: set[str], table: EmbeddedXlTable
) -> EmbeddedXlTable:
    """Expand entries with commas in lists_columns into separate entries in the same column. Do this for
    all tables; keep entries in query_columns as lists.

    Parameters
    ----------
    query_columns
        List of query column names.
    lists_columns
        List of columns that may contain comma-separated lists.
    table
        Table in EmbeddedXlTable format.

    Returns
    -------
    EmbeddedXlTable
        Table in EmbeddedXlTable format with expanded comma entries.
    """
    # Exclude columns that have patterns
    exclude_cols = set(process_map.keys()).union(set(commodity_map.keys()))
    lists_columns = lists_columns.difference(exclude_cols)
    df = table.dataframe
    c = df.map(_has_comma)
    cols_to_make_lists = [
        colname
        for colname in c.columns
        if colname in lists_columns and c[colname].any()
    ]
    cols_to_explode = [
        colname for colname in cols_to_make_lists if colname not in query_columns
    ]

    if len(cols_to_make_lists) > 0:
        # Transform comma-separated strings into lists
        df[cols_to_make_lists] = df[cols_to_make_lists].map(_split_by_commas)
        if len(cols_to_explode) > 0:
            for colname in cols_to_explode:
                # https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.explode.html#pandas.DataFrame.explode
                df = df.explode(colname, ignore_index=True)
    return replace(table, dataframe=df)


def remove_invalid_values(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Remove all entries of any dataframes that are considered invalid. The rules for
    allowing an entry can be seen in the 'constraints' dictionary below.

    Parameters
    ----------
    config

    tables
        List of tables in EmbeddedXlTable format.
    model


    Returns
    -------
    list[EmbeddedXlTable]
        List of tables in EmbeddedXlTable format with disallowed entries removed.
    """
    # TODO: This should be table type specific
    # TODO pull this out
    # Rules for allowing entries. Each entry of the dictionary designates a rule for a
    # a given column, and the values that are allowed for that column.
    constraints = {
        "csets": csets_ordered_for_pcg,
        "region": model.internal_regions,
    }

    # TODO: FI_T and UC_T should take into account whether a specific dimension is required
    skip_tags = {
        Tag.tfm_ava,
        Tag.tfm_mig,
        Tag.tfm_upd,
        Tag.uc_t,
    }

    def remove_invalid_values_table(df):
        is_valid_list = [
            df[colname].isin(values)
            for colname, values in constraints.items()
            if colname in df.columns
        ]
        if is_valid_list:
            is_valid = reduce(lambda a, b: a & b, is_valid_list)
            return df[is_valid].reset_index(drop=True)
        else:
            return df

    for tag, dataframe in tables.items():
        if tag not in skip_tags:
            tables[tag] = remove_invalid_values_table(dataframe)

    model.processes = remove_invalid_values_table(model.processes)
    model.commodities = remove_invalid_values_table(model.commodities)

    return tables


def create_model_units(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Create a dataframe with all units in the model."""
    units_map = {
        "activity": model.processes["tact"].unique(),
        "capacity": model.processes["tcap"].unique(),
        "commodity": model.commodities["unit"].unique(),
        "currency": tables[Tag.currencies]["currency"].unique(),
    }

    model.units = pd.concat(
        [pd.DataFrame({"unit": v, "type": k}) for k, v in units_map.items()]
    )

    return tables


def _milestone_periods(start_year: int, milestones: list[int]) -> DataFrame:
    """Periods of explicit milestone years, with the boundaries TIMES gives milestones that are not period midpoints
    (ppmain's ALTOBJ, as for Veda's milestone lists): each period ends halfway to the next milestone, the first
    begins at the start year, the last ends as far after its milestone as it begins before (to a multiple of 5)."""
    m = list(milestones)
    if not m or m[0] != start_year:
        raise ValueError(f"the first milestone year must be the start year {start_year}: {m}")
    e = [(a + b) // 2 for a, b in zip(m, m[1:])]
    b = [start_year] + [x + 1 for x in e]
    span = m[-1] - b[-1] + 1
    e.append(2 * m[-1] - b[-1] + 1 - (1 if span % 5 else 0))
    df = DataFrame({"d": [y2 - y1 + 1 for y1, y2 in zip(b, e)], "b": b, "e": e, "m": m})
    df["year"] = df["m"]
    return df.astype(int)


def process_time_periods(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    model.start_year = utils.get_scalar(Tag.start_year, tables)
    active_pdef = utils.get_scalar(Tag.active_p_def, tables)
    df = utils.single_table(tables, Tag.time_periods).dataframe

    if active_pdef.lower() not in df.columns:
        # Veda's other definition: explicit milestone years (~Milestoneyears, rows of type "milestoneyear")
        ms = utils.single_table(tables, Tag.milestoneyears).dataframe
        col = active_pdef.lower()
        if col not in ms.columns:
            raise ValueError(f"ActivePDef {active_pdef} is neither a ~TimePeriods nor a ~Milestoneyears column")
        kind = ms[ms.columns[0]].astype(str).str.strip().str.lower()
        years = pd.to_numeric(ms.loc[kind == "milestoneyear", col], errors="coerce").dropna().astype(int)
        model.time_periods = _milestone_periods(int(model.start_year), sorted(years))
        return tables

    active_series = df[active_pdef.lower()]
    # Remove empty rows
    active_series = active_series.dropna()

    df = pd.DataFrame({"d": active_series})
    # Start years = start year, then cumulative sum of period durations
    df["b"] = (active_series.cumsum() + model.start_year).shift(
        1, fill_value=model.start_year
    )
    df["e"] = df.b + df.d - 1
    df["m"] = df.b + ((df.d - 1) // 2)
    df["year"] = df.m

    model.time_periods = df.astype(int)

    return tables


def process_regions(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Read model regions and update model.internal_regions and model.all_regions.

    Include IMPEXP and MINRNW in model.all_regions (defined by default by Veda).
    """
    model.all_regions.update(["IMPEXP", "MINRNW"])
    # Read region settings
    region_def = utils.single_table(tables, Tag.book_regions_map).dataframe
    # A blank BookName repeats the one above (Veda reads the table that way: JRC-EU-TIMES names the book once)
    if "bookname" in region_def.columns:
        region_def = region_def.assign(bookname=region_def["bookname"].ffill())
    # Harmonise the dataframe
    region_def = (
        region_def.dropna(how="any")
        .apply(lambda x: x.str.upper())
        .drop_duplicates(ignore_index=True)
    )
    # Update model.all_regions
    model.all_regions.update(region_def["region"])
    # Determine model.internal_regions
    booknames = set(region_def["bookname"])
    valid_booknames = {
        b
        for b in booknames
        if any(re.match(rf"^VT_{b}_", file, re.IGNORECASE) for file in model.files)
    }
    model.internal_regions.update(
        region_def["region"][region_def["bookname"].isin(valid_booknames)]
    )

    # Print a warning for any region treated as external
    for bookname in booknames.difference(valid_booknames):
        external = region_def["region"][region_def["bookname"] == bookname].to_list()
        logger.warning(
            f"VT_{bookname}_* is not in model files. Treated {external} as external regions."
        )

    # Apply regions filter
    if config.filter_regions:
        keep_regions = model.internal_regions.intersection(config.filter_regions)
        if keep_regions:
            model.internal_regions = keep_regions
        else:
            logger.warning("Regions filter not applied; no valid entries found.")

    return tables


def complete_dictionary(model: TimesModel) -> dict[str, DataFrame]:
    # TODO this depends only on TimesModel -- should we move this to be a method in that class?
    tables = dict()
    for k, v in [
        ("AllRegions", model.all_regions),
        ("Regions", model.internal_regions),
        ("DataYears", model.data_years),
        ("PastYears", model.past_years),
        ("ModelYears", model.model_years),
    ]:
        if "region" in k.lower():
            column_list = ["region"]
        else:
            column_list = ["year"]

        tables[k] = pd.DataFrame(sorted(v), columns=column_list)

    # Dataframes
    for k, v in {
        "Attributes": model.attributes,
        "Commodities": model.commodities,
        "CommodityGroups": model.commodity_groups,
        "Processes": model.processes,
        "Topology": model.topology,
        "Trade": model.trade,
        "TimePeriods": model.time_periods,
        "TimeSlices": model.ts_tslvl,
        "TimeSliceMap": model.ts_map,
        "UserConstraints": model.user_constraints,
        "UCAttributes": model.uc_attributes,
        "Units": model.units,
    }.items():
        if not v.empty:
            tables[k] = v

    return tables


def capitalise_table_values(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Ensure that all table entries are uppercase. Strip leading and trailing whitespace."""

    def capitalise_table_entries(table: EmbeddedXlTable):
        df = table.dataframe
        # Capitalise all entries if column type string
        colnames = df.select_dtypes(include="object").columns
        seen_cols = [colname for colname in colnames if colname in df.columns]
        if len(df) > 0:
            for seen_col in seen_cols:
                # Index of rows with string entries
                i = df[seen_col].apply(lambda x: isinstance(x, str))
                if any(i):
                    df.loc[i, seen_col] = df[seen_col][i].str.upper().str.strip()
            return replace(table, dataframe=df)
        else:
            return table

    return [capitalise_table_entries(table) for table in tables]


def _populate_defaults(
    tag: Tag,
    dataframe: DataFrame,
    col_name: str,
    config: Config,
    attr_col_name: str = "attribute",
):
    """Fill in some of the missing values based on defaults in place."""
    i_relevant_attributes = dataframe[attr_col_name].isin(
        config.veda_attr_defaults[col_name].keys()
    )
    if col_name in dataframe.columns:
        starting_na = i_relevant_attributes & dataframe[col_name].isna()
    else:
        # Add the column if it does not exist, but is needed
        if any(i_relevant_attributes):
            starting_na = i_relevant_attributes
            dataframe[col_name] = pd.NA
        else:
            starting_na = pd.Series(False, index=dataframe.index)

    if any(starting_na):
        attributes = dataframe[starting_na][attr_col_name].unique()
        for attr in attributes:
            i_attr = dataframe[attr_col_name] == attr
            default_values = config.veda_attr_defaults[col_name][attr.upper()]
            for default_value in default_values:
                # Ensure that previously filled values are not overwritten
                current_na = dataframe[col_name].isna()
                remaining_na = starting_na & i_attr & current_na
                if any(remaining_na):
                    if default_value not in config.known_columns[tag]:
                        dataframe.loc[remaining_na, [col_name]] = default_value
                    elif default_value in dataframe.columns:
                        dataframe.loc[remaining_na, [col_name]] = dataframe[
                            remaining_na
                        ][default_value]


def _populate_calculated_defaults(df: DataFrame, model: TimesModel):
    """Determine values of and fill in some indexes."""
    if any(df["cg"] == "veda_cg"):
        i = df["cg"] == "veda_cg"
        df.loc[i, "cg"] = df[i].apply(
            lambda x: model.veda_cgs.get((x["region"], x["process"], x["commodity"])),
            axis=1,
        )


def prepare_for_querying(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Prepare tables for querying by harmonising them and filling in missing values.
    This includes
    - Adding expected columns with NA if they are missing.
    - Expanding year columns if they contain ranges.
    - Applying attribute-specific default values (incl. if specified under a different column).
    - Filling in missing values in year and currency columns with defaults.
    """
    exclude_tags = {Tag.tfm_mig, Tag.tfm_upd}
    attribute_tags = [Tag.fi_t, Tag.uc_t]
    currency = tables[Tag.currencies]["currency"][0]
    mapping_to_defaults = {
        "limtype": "limtype",
        "timeslice": "tslvl",
        "year2": "year2",
    }

    for tag, df in tables.items():
        # Ensure that required columns are present for all tables with attributes
        # TODO: This should probably be further refined.
        if "attribute" in df.columns:
            columns_to_check = set(config.attr_by_index.keys()).difference(df.columns)
            for col in columns_to_check:
                if set(df["attribute"]).intersection(config.attr_by_index[col]):
                    df[col] = pd.NA
        # Expand year column if it contains ranges
        if "year" in df.columns:
            i = df["year"].notna()

            # a range "y1-y2"; Veda's BOH and EOH (beginning, end of horizon) are open ends
            def _end(x, default):
                x = str(x).strip().upper()
                return default if x in ("BOH", "EOH", "") else int(x)

            # only the rows with a range: a given Year2 (TFM_MIG) is kept on the others
            ranged = i & df["year"].astype(str).str.contains("-")
            if "year2" not in df.columns:
                df["year2"] = pd.NA
            if ranged.any():
                years = df.loc[ranged, "year"].astype(str)
                df.loc[ranged, "year2"] = years.map(lambda y: _end(y.split("-")[1], 9999))
                df.loc[ranged, "year"] = years.map(lambda y: _end(y.split("-")[0], 0))
            df.loc[i & (df["year"].astype(str) == ""), "year"] = pd.NA
        if tag not in exclude_tags:
            for colname in df.columns:
                # TODO make this more declarative
                # Apply default values to missing cells

                if colname in mapping_to_defaults and "attribute" in df.columns:
                    isna = df[colname].isna()
                    if any(isna):
                        key = mapping_to_defaults[colname]
                        for value in config.veda_attr_defaults[key].keys():
                            df.loc[
                                isna
                                & df["attribute"].isin(
                                    config.veda_attr_defaults[key][value]
                                ),
                                colname,
                            ] = value
                elif colname == "year":
                    df.loc[df[colname].isna(), [colname]] = model.start_year
                elif colname == "currency":
                    df.loc[df[colname].isna(), [colname]] = currency

        # Do some additional processing for the tables
        if tag in attribute_tags:
            # TODO: should we have a global list of column name -> type?
            if "year" in df.columns:
                df["year"] = pd.to_numeric(df["year"], errors="coerce")
            # Populate commodity and other_indexes based on defaults
            if "original_attr" in df.columns:
                df = _ceff_on_default_groups(df)
            for col in ("commodity", "other_indexes", "cg"):
                _populate_defaults(Tag(tag), df, col, config, "original_attr")

        tables[tag] = df

    return tables


def include_cgs_in_topology(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Include commodity groups in model topology."""
    # Veda: a process with no PrimaryCG whose ACTFLO is given on a default group (CommName DEMO, as the
    # base-year cars' occupancy) has that group as its PCG, not the group's single commodity
    fit, fip = tables[Tag.fi_t], tables[Tag.fi_process]
    if {"attribute", "process"}.issubset(fit.columns):
        on_group = pd.Series(pd.NA, index=fit.index, dtype=object)
        for col in ("other_indexes", "commodity"):
            if col in fit.columns:
                on_group = on_group.fillna(fit[col].where(fit[col].isin(default_pcg_suffixes)))
        # only in the regions where the ACTFLO has a value (a row without a region: every region)
        i = fit["attribute"].astype(str).str.upper().isin({"ACTFLO", "PRC_ACTFLO"}) & on_group.notna()
        if "value" in fit.columns:
            i = i & fit["value"].notna()
        rows = pd.DataFrame({"process": fit.loc[i, "process"], "group": on_group[i]})
        rows["region"] = fit.loc[i, "region"] if "region" in fit.columns else pd.NA
        everywhere = rows[rows["region"].isna()].groupby("process")["group"].last()
        regional = rows[rows["region"].notna()].groupby(["region", "process"])["group"].last()
        for df in (fip, model.processes):
            key = pd.MultiIndex.from_arrays([df["region"], df["process"]])
            group = pd.Series(regional.reindex(key).to_numpy(), index=df.index)
            group = group.fillna(df["process"].map(everywhere))
            j = df["primarycg"].isna() & group.notna()
            df.loc[j, "primarycg"] = group[j]
    # Veda determines default PCG based on predetermined order and presence of OUT/IN commodity
    columns = ["region", "process", "primarycg"]
    i = tables[Tag.fi_process]["primarycg"].isin(default_pcg_suffixes)
    # DataFrame with Veda PCGs specified in the process declaration tables
    reg_prc_veda_pcg = (
        tables[Tag.fi_process]
        .loc[i, columns]
        .drop_duplicates(keep="last", ignore_index=True)
    )

    # Extract commodities and their sets by region
    columns = ["region", "csets", "commodity"]
    comm_set = model.commodities[columns].drop_duplicates(keep="first")

    # Commodity groups by process, region and commodity
    comm_groups = pd.merge(
        model.topology, comm_set, on=["region", "commodity"]
    ).drop_duplicates(keep="last")

    # Add columns for the number of IN/OUT commodities of each type
    _count_comm_group_vectorised(comm_groups)

    def name_comm_group(df: pd.Series) -> str | None:
        """Generate the name of a commodity group based on the member count."""
        if df["commoditygroup"] > 1:
            return df["process"] + "_" + df["csets"] + df["io"][:1]
        elif df["commoditygroup"] == 1:
            return df["commodity"]
        else:
            return None

    # Replace commodity group member count with the name
    comm_groups["commoditygroup"] = comm_groups.apply(name_comm_group, axis=1)

    # Determine default PCG according to Veda's logic
    comm_groups = _process_comm_groups_vectorised(comm_groups, csets_ordered_for_pcg)

    # Add standard Veda PCGS named contrary to name_comm_group
    if reg_prc_veda_pcg.shape[0]:
        io_map = {"I": "IN", "O": "OUT"}
        suffix_to_cset = {suffix: suffix[:3] for suffix in default_pcg_suffixes}
        suffix_to_io = {suffix: io_map[suffix[3]] for suffix in default_pcg_suffixes}
        df = reg_prc_veda_pcg
        df["csets"] = df["primarycg"].replace(suffix_to_cset)
        df["io"] = df["primarycg"].replace(suffix_to_io)
        df["commoditygroup"] = df["process"] + "_" + df["primarycg"]
        columns = ["region", "process", "io", "csets"]
        df = pd.merge(
            df[columns + ["commoditygroup"]],
            comm_groups[columns + ["commodity"]],
            on=columns,
        )
        comm_groups = pd.concat([comm_groups, df])
        comm_groups = comm_groups.drop_duplicates(
            subset=["region", "process", "io", "commodity", "csets", "commoditygroup"],
            keep="last",
            ignore_index=True,
        )

    # TODO: Include info from ~TFM_TOPINS e.g. include RSDAHT2 in addition to RSDAHT

    model.topology = comm_groups

    return tables


def _count_comm_group_vectorised(comm_groups: DataFrame) -> None:
    """Store the number of IN/OUT commodities of the same type per Region and Process in
    CommodityGroup. `comm_groups` is modified in-place.

    Parameters
    ----------
    comm_groups
        'Process' DataFrame with additional columns "commoditygroup"
    """
    cols_to_groupby = comm_groups.columns.difference(["commodity"])
    comm_groups["commoditygroup"] = 0

    comm_groups["commoditygroup"] = (
        comm_groups.groupby(list(cols_to_groupby)).transform("count")
    )["commoditygroup"]
    # set commodity group to 0 for io rows that aren't IN or OUT
    comm_groups.loc[~comm_groups["io"].isin(["IN", "OUT"]), "commoditygroup"] = 0


def _process_comm_groups_vectorised(
    comm_groups: DataFrame, csets_ordered_for_pcg: list[str]
) -> DataFrame:
    """Sets the first commodity group in the list of csets_ordered_for_pcg as the
    default pcg for each region/process/io combination, but setting the io="OUT" subset
    as default before "IN".

    See:
        Section 3.7.2.2, pg 80. of `TIMES Documentation PART IV` for details.

    Parameters
    ----------
    comm_groups
        'Process' DataFrame with columns `["region", "process", "io", "csets", "commoditygroup"]`
    csets_ordered_for_pcg
        List of csets in the order they should be considered for default pcg


    Returns
    -------
        Processed DataFrame with a new column "DefaultVedaPCG" set to True for the default pcg in
        each region/process/io combination.
    """

    def _set_default_veda_pcg(group):
        """For a given [region, process] group, default group is set as the first cset
        in the `csets_ordered_for_pcg` list, which is an output, if one exists,
        otherwise the first input.
        """
        if not group["csets"].isin(csets_ordered_for_pcg).all():
            return group

        for io in ["OUT", "IN"]:
            for cset in csets_ordered_for_pcg:
                group.loc[
                    (group["io"] == io) & (group["csets"] == cset), "DefaultVedaPCG"
                ] = True
                if group["DefaultVedaPCG"].any():
                    break
        return group

    comm_groups["DefaultVedaPCG"] = None
    comm_groups_subset = comm_groups.groupby(
        ["region", "process"], sort=False, as_index=False
    ).apply(_set_default_veda_pcg)
    comm_groups_subset = comm_groups_subset.reset_index(
        level=0, drop=True
    ).sort_index()  # back to the original index and row order
    return comm_groups_subset


def create_model_cgs(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Create model commodity groups."""
    # Single member CGs i.e., CG and commodity are the same
    single_cgs = model.commodities[["region", "commodity"]].drop_duplicates(
        ignore_index=True
    )
    single_cgs["commoditygroup"] = single_cgs["commodity"]
    # Commodity groups from topology
    top_cgs = model.topology[["region", "commodity", "commoditygroup"]].drop_duplicates(
        ignore_index=True
    )
    cgs = pd.concat([single_cgs, top_cgs], ignore_index=True)
    cgs["gmap"] = cgs["commoditygroup"] != cgs["commodity"]
    model.commodity_groups = cgs.dropna().drop_duplicates(ignore_index=True)

    return tables


def process_tradelinks(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Process tradelinks and create model trade (between internal regions)."""
    cols_list = ["origin", "in", "destination", "out", "process"]
    cols_list.extend(dm_cols)
    result = []
    # Include trade between internal regions
    for table in tables:
        if table.tag == Tag.tradelinks_dins:
            df = table.dataframe
            f_links = df.rename(
                columns={
                    "reg1": "origin",
                    "comm1": "in",
                    "reg2": "destination",
                    "comm2": "out",
                }
            )
            result.append(f_links[cols_list])
            # Check if any of the links are bi-directional
            if "b" in df["tradelink"].str.lower().unique():
                b_links = df[df["tradelink"].str.lower() == "b"].rename(
                    columns={
                        "reg1": "destination",
                        "comm1": "out",
                        "reg2": "origin",
                        "comm2": "in",
                    }
                )
                result.append(b_links[cols_list])
    if result:
        top_ire = pd.concat(result).reset_index(drop=True)
        # Discard tradelinks if none of the regions is internal
        i = top_ire["origin"].isin(model.internal_regions) | top_ire[
            "destination"
        ].isin(model.internal_regions)
        model.trade = top_ire[i].reset_index(drop=True)
    else:
        model.trade = pd.DataFrame(columns=cols_list)

    return tables


def complete_model_trade(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Supplement model trade with IRE flows from external regions (i.e. IMPEXP and MINRNW)."""
    veda_set_ext_reg_mapping = {"IMP": "IMPEXP", "EXP": "IMPEXP", "MIN": "MINRNW"}
    veda_ire_sets = model.custom_psets
    # Processes declared IRE directly, in no trade link: an import from IMPEXP if they only have outputs,
    # an export if they only have inputs (as Veda does, e.g. the ambient heat supply MINRENAHT)
    declared = set(model.processes.loc[model.processes["sets"] == "IRE", "process"])
    linked = set(model.trade["process"]) if "process" in model.trade.columns else set()
    loose = declared - linked - set(veda_ire_sets["process"])
    if loose:
        io = model.topology[model.topology["process"].isin(loose)].groupby("process")["io"].agg(set)
        kind = io.map(lambda s: "IMP" if s == {"OUT"} else ("EXP" if s == {"IN"} else None)).dropna()
        if not kind.empty:
            extra = pd.DataFrame({"sets": kind.values, "process": kind.index})
            veda_ire_sets = pd.concat([veda_ire_sets, extra], ignore_index=True)

    # Index of IRE processes in model.processes
    i = model.processes["sets"] == "IRE"
    # IRE processes by region
    ire_prc = model.processes[["region", "process"]][i].drop_duplicates(keep="last")

    # Generate inter-regional exchange topology
    top_ire = model.topology[["region", "process", "commodity", "io"] + list(dm_cols)]
    if config.include_dummy_imports:
        dummy_process_cset = [
            ["NRG", "IMPNRGZ"],
            ["MAT", "IMPMATZ"],
            ["DEM", "IMPDEMZ"],
        ]
        dummy_ire = pd.DataFrame(dummy_process_cset, columns=["csets", "process"])
        dummy_ire = dummy_ire.merge(
            pd.DataFrame(model.internal_regions, columns=["region"]), how="cross"
        )
        # every declared commodity of these types, used by a process or not (as Veda)
        declared = model.commodities[["region", "csets", "commodity"]].drop_duplicates()
        dummy_ire = dummy_ire.merge(
            pd.concat([model.topology[["region", "csets", "commodity"]], declared]).drop_duplicates()
        )
        dummy_ire = dummy_ire.drop(columns=["csets"])
        dummy_ire["io"] = "OUT"
        top_ire = pd.concat([top_ire, dummy_ire])

    top_ire = top_ire.merge(ire_prc)
    top_ire = top_ire.merge(veda_ire_sets)
    top_ire["region2"] = top_ire["sets"].replace(veda_set_ext_reg_mapping)
    top_ire[["origin", "destination", "in", "out"]] = pd.NA
    for io in ("IN", "OUT"):
        index = top_ire["io"] == io
        top_ire.loc[index, [io.lower()]] = top_ire["commodity"].loc[index]
    na_out = top_ire["out"].isna()
    top_ire.loc[na_out, ["out"]] = top_ire["in"].loc[na_out]
    na_in = top_ire["in"].isna()
    top_ire.loc[na_in, ["in"]] = top_ire["out"].loc[na_in]
    is_imp_or_min = top_ire["sets"].isin({"IMP", "MIN"})
    is_exp = top_ire["sets"] == "EXP"
    top_ire.loc[is_imp_or_min, ["origin"]] = top_ire["region2"].loc[is_imp_or_min]
    top_ire.loc[is_imp_or_min, ["destination"]] = top_ire["region"].loc[is_imp_or_min]
    top_ire.loc[is_exp, ["origin"]] = top_ire["region"].loc[is_exp]
    top_ire.loc[is_exp, ["destination"]] = top_ire["region2"].loc[is_exp]
    top_ire = top_ire.drop(columns=["region", "region2", "sets", "io"])
    top_ire = top_ire.drop_duplicates(keep="first", ignore_index=True)

    model.trade = pd.concat([top_ire, model.trade]).reset_index(drop=True)

    return tables


def fill_in_missing_pcgs(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Fill in missing primary commodity groups in model.processes.

    Expand primary commodity groups specified by a suffix.
    Remove indication of auxillary flows from model topology.
    """
    df = model.processes
    # Expand primary commodity groups specified in primarycg column by a suffix
    i = df["primarycg"].isin(default_pcg_suffixes) & df["process"].notna()
    if any(i):
        # Specify primary commodity group based on suffix and the process name.
        df.loc[i, "primarycg"] = df["process"][i] + "_" + df["primarycg"][i]
    default_pcgs = model.topology
    default_pcgs = default_pcgs.loc[
        default_pcgs["DefaultVedaPCG"] == 1,
        ["region", "process", "commoditygroup"],
    ]
    default_pcgs = default_pcgs.rename(columns={"commoditygroup": "primarycg"})
    default_pcgs = pd.merge(
        default_pcgs,
        df.loc[df["primarycg"].isna(), df.columns != "primarycg"],
        how="right",
    )
    df = pd.concat([df, default_pcgs])
    # Keep last if a row appears more than once (disregard primarycg)
    df = df.drop_duplicates(
        subset=[c for c in df.columns if c != "primarycg"],
        keep="last",
    )

    model.processes = df

    # Veda writes ACT_EFF 0 for the auxiliary flows (Comm-IN-A, Comm-OUT-A), which keeps them out of the
    # efficiency (e.g. the ambient heat of heat pumps); placed first, so that data given for them wins
    aux = model.topology[model.topology["io"].isin(["IN-A", "OUT-A"])]
    aux = aux.drop(columns=["io"]).drop_duplicates(subset=["region", "process", "commodity"])
    if not aux.empty and Tag.fi_t in tables:
        fi_t = tables[Tag.fi_t]
        rows = aux.assign(
            attribute="ACT_EFF",
            year=model.start_year,
            timeslice="ANNUAL",
            value=0.0,
        ).reindex(columns=fi_t.columns)
        tables[Tag.fi_t] = pd.concat([rows, fi_t], ignore_index=True)

    # Remove indication of auxillary flows from model topology
    mapping = {"IN-A": "IN", "OUT-A": "OUT"}
    model.topology = model.topology.replace({"io": mapping})

    return tables


def remove_fill_tables(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    # These tables collect data from elsewhere and update the table itself or a region below
    # The collected data is then presumably consumed via Excel references or vlookups
    # TODO: For the moment, assume that these tables are up-to-date. We will need a tool to do this.
    result = []
    for table in tables:
        if table.tag != Tag.tfm_fill and not table.tag == Tag.tfm_fill_r:
            result.append(table)
    return result


def convert_com_tables(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Transform comemi and comagg tables to fi_t."""
    convert_tags = {
        Tag.comemi: {
            "attribute": "vda_emcb",
            "index_column": "other_indexes",
            "other_column": "commodity",
        },
        Tag.comagg: {
            "attribute": "com_agg",
            "index_column": "other_indexes",
            "other_column": "commodity",
        },
        # ~COMAGG_R1C2: the rows are the components, the header columns the aggregates
        Tag.comagg_r1c2: {
            "attribute": "com_agg",
            "index_column": "commodity",
            "other_column": "other_indexes",
        },
    }
    result = []
    for table in tables:
        if table.tag == Tag.prccomemi:
            # ~PRCCOMEMI: emission factors (columns: input commodities) of the emission CommName for the
            # processes matching TechName; kept in long format and applied by apply_prccomemi
            df = table.dataframe
            data_columns = [c for c in df.columns if c not in {"pset_pn", "commodity"}]
            df, names = utils.explode(df, data_columns)
            df["cg"] = names.str.upper()
            result.append(replace(table, dataframe=df.reset_index(drop=True)))
        elif table.tag not in convert_tags:
            result.append(table)
        else:
            target_tag = Tag.fi_t
            info = convert_tags[Tag(table.tag)]
            index_column = info["index_column"]
            other_column = info["other_column"]
            df = table.dataframe
            # Remove columns that are not allowed
            # TODO: Base this on the config file instead
            remove_cols = ["region", "year"]
            df = df.drop(columns=remove_cols, errors="ignore")
            data_columns = [
                colname for colname in df.columns if colname != index_column
            ]
            df, names = utils.explode(df, data_columns)
            df = df.rename(columns={"value": info["attribute"]})
            df[other_column] = names
            df[other_column] = df[other_column].str.upper()

            df = df.reset_index(drop=True)
            # Ensure consistency with tables of the same type
            add_columns = config.add_columns[target_tag].difference(df.columns)
            for col in add_columns:
                df[col] = pd.NA
            result.append(replace(table, dataframe=df, tag=target_tag))

    return result


def process_processes(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Process processes. The steps include:
    - Replace custom sets with standard TIMES sets.
    - Fill in missing ts level values for processes.

    Create model.custom_psets.
    """
    result = []
    veda_sets_to_times = {"IMP": "IRE", "EXP": "IRE", "MIN": "IRE"}
    original_dfs = []
    levels = set(model.ts_tslvl["tslvl"])
    # Veda's default timeslice levels: electricity and CHP plants DAYNITE, heat plants SEASON
    default_tslvl = {
        "ELE": "DAYNITE" if "DAYNITE" in levels else None,
        "CHP": "DAYNITE" if "DAYNITE" in levels else None,
        "HPL": "SEASON" if "SEASON" in levels else None,
    }

    for table in tables:
        if table.tag != Tag.fi_process:
            result.append(table)
        else:
            original_dfs.append(table.dataframe)
            df = table.dataframe.replace({"sets": veda_sets_to_times})
            # Fill in missing ts level values for ELE, CHP and HPL processes
            for pset, level in default_tslvl.items():
                if level:
                    i = (df["sets"] == pset) & df["tslvl"].isna()
                    df.loc[i, "tslvl"] = level
            result.append(replace(table, dataframe=df))

    merged_tables = pd.concat(original_dfs, ignore_index=True)
    i = merged_tables["sets"].isin(veda_sets_to_times.keys())
    model.custom_psets = merged_tables[["sets", "process"]][i].drop_duplicates(
        ignore_index=True
    )

    return result


def _zero_emission_flows(df: DataFrame) -> pd.Series:
    """The records of a data table's flows (region, process, commodities) whose only values are emission
    factors of 0."""
    if not {"attribute", "value", "process"}.issubset(df.columns):
        return pd.Series(False, index=df.index)
    names = _times_attribute_names()
    attr = df["attribute"].astype(str).str.upper()
    emission = attr.map(lambda a: names.get(a, a)) == "FLO_EMIS"
    value = pd.to_numeric(df["value"], errors="coerce")
    zero = emission & (value == 0)
    other = value.notna() & ~zero
    key = [
        df[c].astype(str)
        for c in ["region", "process", "commodity", "commodity-in", "commodity-out", "commodity-in-aux",
                  "commodity-out-aux"]
        if c in df.columns
    ]
    return zero.groupby(key).transform("any") & ~other.groupby(key).transform("any")


_SIDES = {
    "in": ("INPUT", ["commodity-in", "commodity-in-aux"]),
    "out": ("OUTPUT", ["commodity-out", "commodity-out-aux"]),
}


def _zero_flow_rows(df: DataFrame) -> dict[str, pd.Series]:
    """For each side ("in": INPUT, "out": OUTPUT), the records of a data table's rows (process and flows) whose
    INPUT (resp. OUTPUT) values in their region are all 0: Veda creates no such input (output) flow there, neither
    the topology nor the INPUT/OUTPUT data; the row's other attributes (AF, costs) stay."""
    flows = [c for c in ["commodity-in", "commodity-out", "commodity-in-aux", "commodity-out-aux"] if c in df.columns]
    none = pd.Series(False, index=df.index)
    if not flows or not {"attribute", "value", "process"}.issubset(df.columns):
        return {side: none for side in _SIDES}
    attr = df["attribute"].astype(str).str.upper()
    value = pd.to_numeric(df["value"], errors="coerce")
    key = [df[c].astype(str) for c in ["process", *flows, "region"] if c in df.columns]
    out = {}
    for side, (name, cols) in _SIDES.items():
        if not any(c in df.columns for c in cols):
            out[side] = none
            continue
        given = (attr == name) & value.notna()
        has = given.groupby(key).transform("any")
        nonzero = (given & (value != 0)).groupby(key).transform("any")
        out[side] = has & ~nonzero
    return out


def _drop_zero_flow_data(df: DataFrame, topology: DataFrame) -> DataFrame:
    """The INPUT (OUTPUT) records flagged by create_model_topology ("_zero_flow": the side) dropped unless another
    row made their flow (a value for all regions with a 0 in one region keeps the 0 there: SPIPGAS100's SUPRPP)."""
    if "_zero_flow" not in df.columns:
        return df
    side = df["_zero_flow"]
    df = df.drop(columns="_zero_flow")
    if side.isna().all():
        return df
    regional = set(zip(topology["region"], topology["process"], topology["commodity"]))
    anywhere = set(zip(topology["process"], topology["commodity"]))

    def exists(row) -> bool:
        cols = [c for c in _SIDES[side[row.name]][1] if c in row.index]
        coms = [row[c] for c in cols if pd.notna(row[c])]
        if "region" in row.index and pd.notna(row["region"]):
            return any((row["region"], row["process"], c) in regional for c in coms)
        return any((row["process"], c) in anywhere for c in coms)

    flagged = df[side.notna()]
    found = flagged.apply(exists, axis=1).astype(bool)
    return df.drop(index=found.index[~found]).reset_index(drop=True)


def create_model_topology(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Create model topology. Drop rows with missing values in fi_t tables."""
    columns = {
        "region",
        "process",
        "commodity-in",
        "commodity-in-aux",
        "commodity-out",
        "commodity-out-aux",
    }.union(dm_cols)
    topology = pd.DataFrame(columns=list(columns))

    top_info = []

    def process(fit_table):
        df = fit_table.dataframe
        # a flow of a data table whose emission factors are all 0 is no flow (Veda writes neither the topology
        # nor the factors: INDSCO2N, INDSO2N... of CHPINDCSGAS15); inserted zeros (Scen_EmisCO2) are kept
        df = df[~_zero_emission_flows(df)]
        # an INPUT/OUTPUT of 0 is no flow there either (NEUDEMAND00's and TRA_Nav's fuels and the coke ovens'
        # inputs in the regions where they are 0; INDCOK of ICMDRYPRD01 and INDGAS of IISELAFUR01 in SubRES_10):
        # without it, the ETS emission factors of those fuels (Pset_CI) were inserted and the fuels usable
        zero = _zero_flow_rows(df)
        cols = [col for col in columns.intersection(df.columns)]
        top = df[cols].copy()
        for side, (_, side_cols) in _SIDES.items():
            for c in side_cols:
                if c in top.columns:
                    top.loc[zero[side], c] = None
        # Base-year templates: a row's flows belong to the topology of the regions where the row has a value
        # (as in Veda); a row with no value in any region (a pure declaration) holds in every region
        if {"value", "region", "module_type"}.issubset(df.columns) and (df["module_type"] == "base").all():
            # (a row: its process and flows, whatever the attribute: EFF and SHARE-I columns of one row)
            key = [
                df[c].astype(str)
                for c in ["process", *sorted(columns.intersection(df.columns))]
                if c in df.columns and c not in {"region", *dm_cols}
            ]
            has_value = df["value"].notna()
            any_value = has_value.groupby(key).transform("any") if key else has_value
            top_info.append(top.loc[has_value | ~any_value])
        else:
            top_info.append(top)
        # Rows giving INPUT/OUTPUT of a commodity named in CommName (Attribute column layout, as in the
        # base-year templates) make that commodity an input/output of the process, as in Veda
        if {"attribute", "commodity"}.issubset(df.columns):
            attr = df["attribute"].astype(str).str.upper()
            keep = [c for c in ["region", "process", *dm_cols] if c in df.columns]
            for veda_attr, io_col in (("INPUT", "commodity-in"), ("OUTPUT", "commodity-out")):
                rows = df[(attr == veda_attr) & df["commodity"].notna()]
                if "value" in rows.columns:
                    # an INPUT/OUTPUT of 0 is no flow (Veda writes neither the flow nor the topology)
                    value = pd.to_numeric(rows["value"], errors="coerce")
                    rows = rows[value.notna() & (value != 0)]
                if not rows.empty:
                    top_info.append(rows[keep].assign(**{io_col: rows["commodity"]}))
        # Rows with missing values in fi_t tables can now safely be dropped.
        attr = df["attribute"].astype(str).str.upper() if "attribute" in df.columns else None
        flag = pd.Series(None, index=df.index, dtype=object)
        if attr is not None:
            for side, (name, _) in _SIDES.items():
                flag[(attr == name) & zero[side]] = side
        df = df.assign(_zero_flow=flag).dropna(subset=["value"], axis=0, ignore_index=True)
        return replace(fit_table, dataframe=df)

    tables = [process(t) if t.tag == Tag.fi_t else t for t in tables]

    # Drop any table with an emtpy dataframe
    tables = [t for t in tables if not t.dataframe.empty]

    topology = pd.concat(top_info, ignore_index=True)

    topology = pd.melt(
        topology,
        id_vars=["region", "process"] + list(dm_cols),
        var_name="io",
        value_name="commodity",
    )

    topology = topology.replace(
        {
            "io": {
                "commodity-in": "IN",
                "commodity-in-aux": "IN-A",
                "commodity-out": "OUT",
                "commodity-out-aux": "OUT-A",
            }
        },
    )
    topology = topology.dropna(how="any", subset=["process", "commodity"])
    topology = topology.drop_duplicates(keep="first")
    # Populate region column if missing
    topology = topology.fillna({"region": ",".join(model.internal_regions)})
    # Check if dataframe contains entries with commas
    df = topology.map(_has_comma)
    cols_with_comma = [col for col in df.columns if df[col].any()]
    if cols_with_comma:
        # Convert entries with commas to lists
        topology = topology.map(_split_by_commas)
        # Explode lists to rows
        for col in cols_with_comma:
            topology = topology.explode(col, ignore_index=True)
    model.topology = topology

    return [
        replace(t, dataframe=_drop_zero_flow_data(t.dataframe, topology)) if t.tag == Tag.fi_t else t
        for t in tables
    ]


def remove_zero_efficiency_processes(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Veda creates no base-year template process in a region where its EFF is 0 (e.g. the electricity
    autoproducers of JRC-EU-TIMES): drop the process, its topology and its data there."""
    df = tables[Tag.fi_t]
    if not {"attribute", "process", "region", "value"}.issubset(df.columns):
        return tables
    eff = df[
        (df["attribute"].astype(str).str.upper() == "EFF")
        & (df["module_type"] == "base")
        & df["process"].notna()
        & df["region"].notna()
    ]
    value = pd.to_numeric(eff["value"], errors="coerce")

    def key(d: DataFrame) -> pd.Series:
        return d["region"].astype(str) + "|" + d["process"].astype(str)

    drop = set(key(eff[value == 0])) - set(key(eff[value != 0]))
    if not drop:
        return tables
    logger.info(f"{len(drop)} base-year processes not created where their EFF is 0")
    tables[Tag.fi_t] = df[~key(df).isin(drop)].reset_index(drop=True)
    model.processes = model.processes[~key(model.processes).isin(drop)]
    model.topology = model.topology[~key(model.topology).isin(drop)]
    return tables


def apply_topology_insertions(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """~TFM_TOPINS: the commodities matching Cset_CN become inputs (value IN) or outputs (OUT) of the
    processes matching the Pset_* columns (PN: name, CI/CO: an input/output commodity), as in Veda."""
    insertions = [t for t in tables if t.tag == Tag.tfm_topins]
    if not insertions:
        return tables
    top = model.topology
    new_rows = []
    for table in insertions:
        for _, row in table.dataframe.iterrows():
            io = str(row.get("value", "")).strip().upper()
            pattern = row.get("cset_cn")
            if io not in {"IN", "OUT"} or pd.isna(pattern):
                continue
            here = top[top["region"] == row["region"]]
            processes = set(here["process"])
            for col, side in (("pset_pn", None), ("pset_ci", "IN"), ("pset_co", "OUT")):
                if pd.isna(row.get(col)):
                    continue
                if side is None:
                    names = here[["process"]].drop_duplicates()
                    matched = filter_by_pattern(
                        df_indexed_by_col(names, "process"), str(row[col]).upper()
                    )
                else:
                    flows = here[here["io"].str.startswith(side)]
                    coms = filter_by_pattern(
                        df_indexed_by_col(flows[["commodity"]], "commodity"),
                        str(row[col]).upper(),
                    )
                    matched = set(flows.loc[flows["commodity"].isin(coms), "process"])
                processes &= matched
            names = pd.concat(
                [here[["commodity"]], pd.DataFrame({"commodity": [str(pattern).upper()]})]
            )
            commodities = filter_by_pattern(
                df_indexed_by_col(names, "commodity"), str(pattern).upper()
            )
            for process in sorted(processes):
                for commodity in sorted(commodities):
                    new_rows.append(
                        {
                            "region": row["region"],
                            "process": process,
                            "commodity": commodity,
                            "io": io,
                            **{c: row.get(c) for c in dm_cols},
                        }
                    )
    if new_rows:
        model.topology = pd.concat(
            [top, pd.DataFrame(new_rows)], ignore_index=True
        ).drop_duplicates(subset=["region", "process", "commodity", "io"], keep="first")
    return [t for t in tables if t.tag != Tag.tfm_topins]


def generate_dummy_processes(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Define dummy processes and specify default cost data for them to ensure that a
    TIMES model can always be solved.

    This covers situations when a commodity cannot be supplied by other means.
    Significant cost is usually associated with the activity of these processes to
    ensure that they are used as a last resort
    """
    if config.include_dummy_imports:
        # TODO: Activity units below are arbitrary. Suggest Veda devs not to have any.
        dummy_processes = [
            ["IMPNRGZ", "Dummy Import of NRG", "PJ", "NRG"],
            ["IMPMATZ", "Dummy Import of MAT", "MT", "MAT"],
            ["IMPDEMZ", "Dummy Import of DEM", "PJ", "DEM"],
            ["IMPDUCZ", "Dummy Import of UC", "PJ", "NRG"],
        ]

        process_declarations = pd.DataFrame(
            dummy_processes,
            columns=["process", "description", "tact", "primarycg"],
        )
        # Characteristics that are the same for all dummy processes
        additional_cols = {
            "sets": "IMP",
            "tslvl": "ANNUAL",
        }
        for col, value in additional_cols.items():
            process_declarations[col] = value

        process_data_specs = process_declarations[["process"]].copy()
        # Provide an empty value in case an upd table is used to provide data
        process_data_specs["ACTCOST"] = ""

        mapping = {Tag.fi_process: process_declarations, Tag.fi_t: process_data_specs}

        for tag, df in mapping.items():
            # Ensure consistency with tables of the same type
            add_columns = config.add_columns[tag].difference(df.columns)
            for col in add_columns:
                df[col] = pd.NA
            # Append the table to the list of tables
            tables.append(
                EmbeddedXlTable(
                    tag=tag,
                    uc_sets={},
                    sheetname="",
                    range="",
                    filename="",
                    dataframe=df,
                )
            )

    return tables


def harmonise_tradelinks(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Transform tradelinks to tradelinks_dins."""
    result = []
    for table in tables:
        if table.tag == Tag.tradelinks:
            df = table.dataframe
            trd_direction = table.sheetname.lower().split("_")[0]
            comm = df.columns[0]
            destinations = [c for c in df.columns if c != comm]
            df = df.rename(columns={comm: "origin"})
            df = pd.melt(
                df, id_vars=["origin"], value_vars=destinations, var_name="destination"
            ).dropna(subset="value")
            # Ensure that values stored in the value column are numeric if they can be converted to numeric
            numeric_values = pd.to_numeric(df["value"], errors="coerce")
            # Remove rows for which the value is 0 (e.g. no trade)
            df = df[numeric_values != 0]
            # Create a process column
            df["process"] = pd.NA
            # Process name may be specified in the value column
            # Any value that cannot be converted to numeric is assumed to be a process name
            i = numeric_values.loc[df.index].isna()
            if any(i):
                # Replace the values in the process column (i.e. NAs) with valid process names
                df.loc[i, ["process"]] = df.loc[i, "value"]
            df = df.drop(columns=["value"])
            # Uppercase values in process and destination columns
            df["process"] = df["process"].str.upper()
            df["destination"] = df["destination"].str.upper()
            df = df.drop_duplicates(keep="first", ignore_index=True)

            pairs = df[["origin", "destination"]]
            sorted_pairs = pd.Series(
                list(zip(pairs.min(axis=1), pairs.max(axis=1))), index=df.index
            )
            if trd_direction == "uni":
                df["tradelink"] = "u"
            elif trd_direction == "bi":
                df["tradelink"] = "b"
            else:
                df["tradelink"] = 1
                # Determine whether a trade link is bi- or unidirectional
                # Sorted region pairs (i.e. independent of direction)
                df["regions"] = sorted_pairs
                trd_type = (
                    df.groupby(by=["regions", "process"], dropna=False)["tradelink"]
                    .agg("count")
                    .reset_index()
                )
                trd_type = trd_type.replace({"tradelink": {1: "u", 2: "b"}})
                df = df.drop(columns=["tradelink"])
                df = df.merge(trd_type, how="left", on=["regions", "process"])

            # Add a column containing linked regions (directionless for bidirectional links)
            # Unidirectional links follow origin-destination pattern
            df["regions"] = list(zip(df["origin"], df["destination"]))
            # Some of the links are bidirectional
            i_b = df["tradelink"] == "b"
            # They are sorted
            df.loc[i_b, "regions"] = sorted_pairs[i_b]

            # Drop tradelink (bidirectional) duplicates
            df = df.drop_duplicates(
                subset=["regions", "process", "tradelink"], keep="last"
            )
            df = df.drop(columns=["regions"])
            df["comm"] = comm.upper()
            df["comm1"] = df["comm"]
            df["comm2"] = df["comm"]
            df = df.rename(columns={"origin": "reg1", "destination": "reg2"})
            # Use Veda approach to naming of trade processes if process name is missing
            i = df["process"].isna()
            if any(i):
                df.loc[i, ["process"]] = df[i].apply(
                    lambda row: "T"
                    + "_".join(
                        [
                            row["tradelink"].upper(),
                            row["comm"],
                            row["reg1"],
                            row["reg2"],
                            "01",
                        ]
                    ),
                    axis=1,
                )
            result.append(replace(table, dataframe=df, tag=Tag.tradelinks_dins))
        else:
            result.append(table)

    return result


def is_year(col_name):
    """A column name is a year if it is an int >= 0."""
    return col_name.isdigit() and int(col_name) >= 0


def process_drvr_tables(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Process DRVR_TABLE, DRVR_ALLOCATION and SERIES tables."""
    result = []
    for table in tables:
        tag = Tag(table.tag)
        if tag not in [Tag.drvr_table, Tag.series]:
            result.append(table)
        else:
            df = table.dataframe
            known_cols = config.known_columns[tag]
            # Other columns are those that are not in known_cols. They are expected to represent years
            other_cols = [col for col in df.columns if col not in known_cols]
            # Create a dictionary of columns to keep (if they represent years) and rename
            keep_rename_cols = {
                col: col.lstrip(r"\~")
                for col in other_cols
                if col.startswith(r"\~") and is_year(col.lstrip(r"\~"))
            }
            # Drop columns that are not in known_cols and do not represent years
            drop_cols = [col for col in other_cols if col not in keep_rename_cols]
            if drop_cols:
                # Print a warning that columns will be dropped
                logger.warning(
                    f"Columns {drop_cols} will be dropped from {tag} table found in {table.filename}, sheet {table.sheetname} and range {table.range}."
                )
                # Remove columns that are either not known or represent years
                df = df.drop(columns=drop_cols, errors="ignore")
            # Remove \~ from columns representing years
            if keep_rename_cols:
                df = df.rename(columns=keep_rename_cols)
            else:
                # Print a warning that no year columns were specified and the table will be dropped
                logger.warning(
                    f"No year columns specified in the expected format. Dropping {tag} table found in {table.filename}, sheet {table.sheetname} and range {table.range}."
                )
                continue
            # Melt the dataframe to long format
            df = pd.melt(
                df,
                id_vars=list(known_cols),
                var_name="year",
                value_name="value",
            )
            result.append(replace(table, dataframe=df))
    return result


def process_transform_table_variants(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Reduces variants of TFM_INS like TFM_INS-TS to TFM_INS."""

    def has_no_wildcards(list):
        return all(
            list.apply(
                lambda x: x is not None
                and x[0] != "-"
                and "*" not in x
                and "," not in x
                and "?" not in x
                and "_" not in x
            )
        )

    result = []
    for table in tables:
        tag = Tag(table.tag)
        if tag in [
            Tag.tfm_dins_ts,
            Tag.tfm_ins_ts,
            Tag.tfm_upd_ts,
        ]:
            # ~TFM_INS-TS: Gather columns whose names are years into a single "Year" column:
            df = table.dataframe

            if "year" in df.columns:
                raise ValueError(f"TFM_INS-TS table already has Year column: {table}")

            other_columns = [
                col_name for col_name in df.columns if not is_year(col_name)
            ]
            df = pd.melt(
                df,
                id_vars=other_columns,
                var_name="year",
                value_name="value",
                ignore_index=False,
            )
            # Convert the year column to integer
            df["year"] = df["year"].astype("int")
            result.append(
                replace(table, dataframe=df, tag=Tag(tag.value.split("-")[0]))
            )
        elif tag in [
            Tag.tfm_dins_at,
            Tag.tfm_ins_at,
            Tag.tfm_upd_at,
        ]:
            # ~TFM_INS-AT: Gather columns with attribute names into a single "Attribute" column
            df = table.dataframe
            if "attribute" in df.columns:
                raise ValueError(
                    f"TFM_INS-AT table already has Attribute column: {table}"
                )
            other_columns = [
                col_name
                for col_name in df.columns
                if col_name.upper() not in (config.all_attributes | config.attr_aliases)
            ]
            df = pd.melt(
                df,
                id_vars=other_columns,
                var_name="attribute",
                value_name="value",
                ignore_index=False,
            )
            # Convert the attribute column to uppercase
            df["attribute"] = df["attribute"].str.upper()
            result.append(
                replace(table, dataframe=df, tag=Tag(tag.value.split("-")[0]))
            )
        else:
            result.append(table)

    return result


def process_transform_tables(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Process transform tables."""
    regions = model.internal_regions
    # TODO: Add other tfm tags?
    tfm_tags = [
        Tag.tfm_ava,
        Tag.tfm_dins,
        Tag.tfm_ins,
        Tag.tfm_ins_txt,
        Tag.tfm_topins,
        Tag.tfm_upd,
        Tag.tfm_mig,
        Tag.tfm_comgrp,
    ]

    result = []
    dropped = []
    for table in tables:
        tag = Tag(table.tag)

        if tag not in tfm_tags:
            result.append(table)

        elif tag in tfm_tags:
            df = table.dataframe

            # Standardize column names
            known_columns = config.known_columns[tag]

            # Handle Regions:
            # Check whether any of model regions (or AllRegions alone, as in JRC-EU-TIMES) are among columns
            if set(df.columns).isdisjoint({x.lower() for x in regions} | {"allregions"}):
                if "region" not in df.columns:
                    # If there's no region information at all, this table is for all regions:
                    df["region"] = ["allregions"] * len(df)
                # Else, we only have a "region" column so handle it below
            else:
                if "region" in df.columns:
                    raise ValueError(
                        "ERROR: table has a column called region as well as columns with"
                        f" region names:\n{table}\n{df.columns}"
                    )
                # In the absence of the "region" column values in the "value" column apply to all regions
                if "value" in df.columns:
                    df = df.rename(columns={"value": "allregions"})
                # We have columns whose names are regions, so gather them into a "region" column:
                region_cols = [
                    col_name
                    for col_name in df.columns
                    if col_name in set([x.lower() for x in regions]) | {"allregions"}
                ]
                other_columns = [
                    col_name for col_name in df.columns if col_name not in region_cols
                ]
                df = pd.melt(
                    df,
                    id_vars=other_columns,
                    var_name="region",
                    value_name="value",
                    ignore_index=False,
                )
                # retain original row order (AllRegions before the region columns within a row)
                df = df.sort_index(kind="stable")
                df["_row"] = df.index
                df = df.reset_index(drop=True)
            # Remove any rows with missing values in the "value" column, if present
            # TODO: Should the tables without a "value" column be dropped?
            if "value" in df.columns:
                df = df.dropna(subset=["value"], axis=0, ignore_index=True)
            df["_from_all"] = df["region"].astype(str).str.lower() == "allregions"
            # Substitute allregions with the regions set, except if in TFM_UPD or TFM_MIG table
            if tag not in {Tag.tfm_upd, Tag.tfm_mig}:
                df["region"] = df["region"].map(
                    lambda x: regions if x == "allregions" else x
                )
            else:
                # This avoids generating a condition for region in query
                df.loc[df["region"] == "allregions", "region"] = pd.NA
            # This expands any set of regions in the region column into one row for each region:
            df = df.explode(["region"])
            # Convert region names to uppercase
            df["region"] = df["region"].str.upper()
            # A region's own column overrides AllRegions in the same row (as in Veda)
            if "_row" in df.columns and tag not in {Tag.tfm_upd, Tag.tfm_mig}:
                key = df["_row"].astype(str) + "|" + df["region"].astype(str)
                specific = set(key[~df["_from_all"]])
                df = df[~(df["_from_all"] & key.isin(specific))]
            # Remove unknown columns and add missing known columns:
            unknown_columns = [
                col_name
                for col_name in df.columns
                if col_name not in known_columns | {"region", "value"}
            ]
            df = df.drop(columns=unknown_columns)

            result.append(replace(table, dataframe=df))
        else:
            dropped.append(table)

    if len(dropped) > 0:
        # TODO handle
        by_tag = [
            (key, list(group))
            for key, group in groupby(
                sorted(dropped, key=lambda t: t.tag), lambda t: t.tag
            )
        ]
        for key, group in by_tag:
            logger.warning(
                f"Dropped {len(group)} transform tables ({key}) rather than processing them"
            )

    return result


def process_transform_availability(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    """Process transform availability tables.
    Steps include:
    - Removing rows with missing values in the "value" column.
    """
    result = []
    for table in tables:
        if table.tag == Tag.tfm_ava:
            if "value" not in table.dataframe.columns:
                raise ValueError(f"~TFM_AVA without a value column: {table.filename} {table.sheetname} "
                                 f"{table.range}: columns {list(table.dataframe.columns)}")
            result.append(
                replace(table, dataframe=table.dataframe.dropna(subset="value"))
            )
        else:
            result.append(table)

    return result


def filter_by_pattern(df: DataFrame, pattern: str) -> set[str]:
    """Filter dataframe index by a pattern specifying which items to include and/or exclude.
    Return a set of corresponding items from the first (and only) column in the dataframe.
    """
    map = {"include": utils.create_regexp, "exclude": utils.create_negative_regexp}
    sets = dict()
    for action, regex_maker in map.items():
        sets[action] = set(
            df.filter(regex=regex_maker(pattern), axis="index").iloc[:, 0]
        )

    return sets["include"].difference(sets["exclude"])


def get_matching_items(
    row: pd.Series, topology: dict[str, DataFrame], item_map: dict[str, str]
) -> list[str] | None:
    """Return a list of items that match conditions in the given row."""
    matching_items = None
    excluded = set()
    for col, key in item_map.items():
        if col in row.index and pd.notna(row[col]):
            item_set = topology[key]
            pattern = utils.remove_whitespace(row[col].upper())
            if not utils.remove_negative_patterns(pattern):
                # only exclusions: every item but those they match, whether or not it has such a flow (as Veda:
                # "-BIOETHA" in Pset_CO keeps the export processes, which have no output)
                excluded |= set(
                    item_set.filter(
                        regex=utils.create_negative_regexp(pattern), axis="index"
                    ).iloc[:, 0]
                )
                continue
            filtered = filter_by_pattern(item_set, pattern)
            matching_items = (
                matching_items.intersection(filtered)
                if matching_items is not None
                else filtered
            )
    if matching_items is None and excluded:
        by_name = next(k for k in item_map.values() if k.endswith("_by_name"))
        matching_items = set(topology[by_name].iloc[:, 0])

    return list(matching_items - excluded) if matching_items is not None else None


def df_indexed_by_col(df: DataFrame, col: str) -> DataFrame:
    """Set df index using an existing column; make index uppercase."""
    df = df.dropna().drop_duplicates()
    index = df[col].str.upper()
    df = df.set_index(index).rename_axis("index")

    if len(df.columns) > 1:
        df = df.drop(columns=col)
    return df


def generate_topology_dictionary(
    tables: dict[str, DataFrame], model: TimesModel
) -> dict[str, DataFrame]:
    # We need to be able to fetch processes based on any combination of name, description, set, comm-in, or comm-out
    # So we construct tables whose indices are names, etc. and use pd.filter
    pros = model.processes
    coms = model.commodities
    pros_sets = pd.concat(
        [
            pros[["process", "sets"]].drop_duplicates(),
            model.custom_psets,
            model.user_psets,
        ],
        ignore_index=True,
    )
    coms_sets = pd.concat(
        [coms[["commodity", "csets"]].drop_duplicates(), model.user_csets],
        ignore_index=True,
    )
    pros_and_coms = model.topology[["process", "commodity", "io"]]
    # the trade links' flows (an export's input, an import's output), as in Veda: NetZero's UCE_LimitAll_EE32_5
    # counts the activity of every process consuming ELCNUC*, the French nuclear export links among them
    trade = model.trade
    if not trade.empty and {"process", "in", "out"}.issubset(trade.columns):
        flows = pd.concat(
            [
                trade[["process", "in"]].rename(columns={"in": "commodity"}).assign(io="IN"),
                trade[["process", "out"]].rename(columns={"out": "commodity"}).assign(io="OUT"),
            ],
            ignore_index=True,
        ).dropna()
        pros_and_coms = pd.concat([pros_and_coms, flows], ignore_index=True)
    # emission outputs given by a non-zero emission factor (ENV_ACT~ELCSCO2N...) are outputs too, as in Veda
    # (a factor of 0 is no flow: CHPINDCSGAS15's INDSCO2N of 0 does not make it a *SCO2N producer)
    emission_attrs = {"ENV_ACT", "ENVACT", "FLO_EMIS"}
    env = set(coms.loc[coms["csets"] == "ENV", "commodity"].astype(str).str.upper())
    fit = tables.get(Tag.fi_t)
    if fit is not None and {"attribute", "process", "commodity"}.issubset(fit.columns):
        i = fit["attribute"].astype(str).str.upper().isin(emission_attrs)
        i = i & fit["commodity"].astype(str).str.upper().isin(env) & fit["process"].notna()
        if "value" in fit.columns:
            i = i & (pd.to_numeric(fit["value"], errors="coerce").fillna(0) != 0)
        emissions = fit.loc[i, ["process", "commodity"]].assign(io="OUT")
        pros_and_coms = pd.concat([pros_and_coms, emissions], ignore_index=True)
    pros_and_coms = pros_and_coms.drop_duplicates()
    dictionary = _topology_dictionary(pros, coms, pros_sets, coms_sets, pros_and_coms)
    # and those inserted by transformation tables (Scen_EmisCO2's FLO_EMIS of ELCSCO2N for "EU*,PU*,CO*" with
    # "*seq*,*CCS*" in their description), which Veda's later scenarios see (Pset_CO *SCO2N for the CCS plants)
    ins = tables.get(Tag.tfm_ins)
    if ins is not None and {"attribute", "cset_cn"}.issubset(ins.columns):
        j = ins["attribute"].astype(str).str.upper().isin(emission_attrs) & ins["cset_cn"].notna()
        if "value" in ins.columns:
            j = j & (pd.to_numeric(ins["value"], errors="coerce").fillna(0) != 0)
        env_names = dictionary["commodities_by_name"]
        env_names = env_names[env_names.index.isin(env)]
        rows = []
        for _, row in ins[j].iterrows():
            processes = get_matching_items(row, dictionary, process_map)
            if not processes:
                continue
            commodities = filter_by_pattern(env_names, utils.remove_whitespace(str(row["cset_cn"]).upper()))
            rows += [(p, c) for p in processes for c in commodities]
        if rows:
            inserted = pd.DataFrame(rows, columns=["process", "commodity"]).assign(io="OUT")
            pros_and_coms = pd.concat([pros_and_coms, inserted], ignore_index=True).drop_duplicates()
            dictionary = _topology_dictionary(pros, coms, pros_sets, coms_sets, pros_and_coms)
    return dictionary


def _topology_dictionary(
    pros: DataFrame,
    coms: DataFrame,
    pros_sets: DataFrame,
    coms_sets: DataFrame,
    pros_and_coms: DataFrame,
) -> dict[str, DataFrame]:
    """Processes and commodities indexed by name, description, set, input and output, for wildcard matching."""
    dictionary = dict()
    i_comm_in = pros_and_coms["io"] == "IN"
    i_comm_out = pros_and_coms["io"] == "OUT"
    dict_info = [
        {"key": "processes_by_name", "df": pros[["process"]], "col": "process"},
        {
            "key": "processes_by_desc",
            "df": pros[["process", "description"]],
            "col": "description",
        },
        {"key": "processes_by_sets", "df": pros_sets, "col": "sets"},
        {
            "key": "processes_by_comm_in",
            "df": pros_and_coms[["process", "commodity"]][i_comm_in],
            "col": "commodity",
        },
        {
            "key": "processes_by_comm_out",
            "df": pros_and_coms[["process", "commodity"]][i_comm_out],
            "col": "commodity",
        },
        {"key": "commodities_by_name", "df": coms[["commodity"]], "col": "commodity"},
        {
            "key": "commodities_by_desc",
            "df": coms[["commodity", "description"]],
            "col": "description",
        },
        {"key": "commodities_by_sets", "df": coms_sets, "col": "csets"},
    ]

    for entry in dict_info:
        dictionary[entry["key"]] = df_indexed_by_col(entry["df"], entry["col"])

    return dictionary


def process_user_defined_sets(
    config: Config, tables: dict[str, DataFrame], model: TimesModel
) -> dict[str, DataFrame]:
    """Process user-defined sets."""
    # Create a list of tuples containing the tag, type of entity, set_type, name of the
    # relevant times set, entity map, and a name of the column containing sets
    to_process = [
        (Tag.tfm_csets, "commodity", "cset_set", "COM_TYPE", commodity_map, "csets"),
        (Tag.tfm_psets, "process", "pset_set", "PRC_GRP", process_map, "sets"),
    ]
    # Process only those tables that were found in the input.
    to_process = [
        (t, i, w, s, m, n) for (t, i, w, s, m, n) in to_process if t in tables
    ]

    def _unresolved_sets(
        df: DataFrame, set_type: str, resolved_sets: set[str]
    ) -> pd.Series:
        """Checks whether any sets in the column are not in the resolved sets."""
        # Separate set_name column from the rest of the dataframe and explode it
        sets_col = df[[set_type]].map(_split_by_commas).explode(column=set_type)
        # Remove any leading dashes
        sets_col[set_type] = sets_col[set_type].str.lstrip("-")
        # Check whether any user-defined sets depend on non-TIMES sets
        i_unresolved_sets = (
            ~sets_col[set_type].isin(resolved_sets) & sets_col[set_type].notna()
        )
        # Make sure that the index is unique by aggregating
        return i_unresolved_sets.groupby(i_unresolved_sets.index).any()

    for tag, item_type, set_type, times_set, item_map, set_col_name in to_process:
        start_time = time.time()
        df = tables[tag]
        logger.debug(
            f"process_user_defined_sets in {tag}. Item: {item_type}, set type: {set_type},"
            f" TIMES set: {times_set}, mapping: {item_map}, sets column name: {set_col_name}"
        )
        df_rows = []
        if set_type in df.columns:
            resolved_sets = set(config.times_sets[times_set])
            for i in range(len(df)):
                current_length = len(df)
                i_unresolved_sets = _unresolved_sets(df, set_type, resolved_sets)
                df_rows.append(df[~i_unresolved_sets])
                resolved_sets = resolved_sets.union(df["set_name"][~i_unresolved_sets])
                df = df[i_unresolved_sets]
                if len(df) == current_length or df.empty:
                    # No more resolvable sets
                    if not df.empty:
                        logger.warning(
                            f"process_user_defined_sets in {tag}: unable to create sets based on the input: {df}"
                        )
                    break
        else:
            # If no set_name column, then all rows are independent
            df_rows.append(df)

        for df_row in df_rows:
            dictionary = generate_topology_dictionary(tables, model)
            row = _match_wildcards(
                df_row,
                item_map,
                dictionary,
                item_type,
                explode=True,
            )
            row = row.rename(columns={"set_name": set_col_name})[
                [set_col_name, item_type]
            ].dropna(how="any")
            # Add set to model user sets
            if tag == Tag.tfm_csets:
                model.user_csets = pd.concat([model.user_csets, row], ignore_index=True)
            elif tag == Tag.tfm_psets:
                model.user_psets = pd.concat([model.user_psets, row], ignore_index=True)

        logger.info(
            f"  process_user_defined_sets: {tag} took {time.time() - start_time:.2f} seconds for {len(df)} rows"
        )

    return tables


def process_wildcards(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Process wildcards in the tables."""
    tags = [
        Tag.tfm_ava,
        Tag.tfm_comgrp,
        Tag.tfm_ins,
        Tag.tfm_ins_txt,
        Tag.tfm_mig,
        Tag.tfm_upd,
        Tag.uc_t,
    ]
    dictionary = generate_topology_dictionary(tables, model)
    item_maps = {
        "process": process_map,
        "commodity": commodity_map,
    }

    for tag in tags:
        if tag in tables:
            start_time = time.time()
            df = tables[tag]

            df = _mark_trade_side(df)
            if tag != Tag.uc_t:
                df = _mark_inputs(df)
            for item_type in ["process", "commodity"]:
                item_map = item_maps[item_type]
                if set(df.columns).intersection(set(item_map.keys())):
                    df = _match_wildcards(
                        df,
                        item_map,
                        dictionary,
                        item_type,
                        explode=False,
                    )

            inserts = df if tag == Tag.tfm_ins else tables.get(Tag.tfm_ins)
            df = _apply_attrib_cond(
                df, tables.get(Tag.fi_t), [tables.get(Tag.tfm_dins), inserts], model.processes
            )
            tables[tag] = df

            # TODO: Should the tool alert about the following?
            # logger.warning("a row matched no processes or commodities")
            logger.info(
                f"  process_wildcards: {tag} took {time.time() - start_time:.2f} seconds for {len(df)} rows"
            )
    return tables


@functools.cache
def _times_attribute_names() -> dict[str, str]:
    """Veda attribute aliases and their TIMES names (STOCK: PRC_RESID...)."""
    path = os.path.join(os.path.dirname(__file__), "config", "veda-attr-defaults.json")
    with open(path) as f:
        info = json.load(f)
    return {k.upper(): v["times-attribute"].upper() for k, v in info.items() if "times-attribute" in v}


def _mark_trade_side(df: DataFrame) -> DataFrame:
    """Before the wildcards are matched: a row selecting processes by their inputs (Pset_CI) only, or by their
    outputs (Pset_CO) only, reaches a trade link on that side only (see _keep_trade_side)."""
    def positive(col):
        # a pattern of exclusions only ("-BIOEMHV,-BIOETHA") selects every process, flows or not (exports too)
        if col not in df.columns:
            return pd.Series(False, index=df.index)
        return df[col].map(
            lambda x: isinstance(x, str) and bool(utils.remove_negative_patterns(utils.remove_whitespace(x.upper())))
        )

    ci, co = positive("pset_ci"), positive("pset_co")
    if not (ci ^ co).any():
        return df
    df = df.copy()
    df["trade_side"] = None
    df.loc[ci & ~co, "trade_side"] = "IN"
    df.loc[co & ~ci, "trade_side"] = "OUT"
    return df


def _mark_inputs(df: DataFrame) -> DataFrame:
    """Before the wildcards are matched: the input pattern (Pset_CI) of a row that selects processes by their inputs,
    for _keep_regional_inputs once the rows are by region."""
    if "pset_ci" not in df.columns:
        return df
    pattern = df["pset_ci"].map(
        lambda x: utils.remove_whitespace(x.upper())
        if isinstance(x, str) and utils.remove_negative_patterns(utils.remove_whitespace(x.upper()))
        else None
    )
    if pattern.isna().all():
        return df
    return df.assign(pset_ci_regional=pattern)


def _keep_regional_inputs(df: DataFrame, topology: DataFrame, trade: DataFrame) -> DataFrame:
    """Once rows are by region and process: a row that selected processes by their inputs (Pset_CI) keeps a process
    in a region only where it has such an input there, as Veda matches the regional topology. ZIETASSUMPTIONS_DRATE's
    0.12 for the consumers of IND* is not for Lithuania's ICMFINPRO00, which has no IND* input there (only in other
    countries), nor are Scen_EmisCO2's factors for fuels a process does not use in that country. Trade links are
    _keep_trade_side's."""
    if "pset_ci_regional" not in df.columns:
        return df
    pattern = df["pset_ci_regional"]
    df = df.drop(columns="pset_ci_regional")
    if "region" not in df.columns or "process" not in df.columns or topology.empty:
        return df
    rows = pattern.notna() & df["region"].notna() & df["process"].notna()
    if not trade.empty and "process" in trade.columns:
        rows &= ~df["process"].isin(set(trade["process"]))
    if not rows.any():
        return df
    inputs = topology.loc[topology["io"] == "IN", ["region", "process", "commodity"]].drop_duplicates()
    names = df_indexed_by_col(inputs[["commodity"]], "commodity")
    keep = []
    for pat, idx in df[rows].groupby(pattern[rows]).groups.items():
        coms = filter_by_pattern(names, pat)
        flows = inputs.loc[inputs["commodity"].isin(coms), ["region", "process"]].drop_duplicates()
        cand = df.loc[idx, ["region", "process"]].reset_index()
        keep.extend(cand.merge(flows, on=["region", "process"])["index"])
    drop = rows & ~df.index.isin(keep)
    return df[~drop].reset_index(drop=True)


def _keep_trade_side(df: DataFrame, trade: DataFrame) -> DataFrame:
    """Once rows are by region and process: a trade link matched by its input is kept in its export region, by its
    output in its import region, as Veda matches the regional topology (ZIETASSUMPTIONS' START 2100 of the processes
    consuming ELCNUC* is for TU_ELCNUC_FR_BE_01 in France, not in Belgium)."""
    if "trade_side" not in df.columns:
        return df
    side = df["trade_side"]
    df = df.drop(columns="trade_side")
    if trade.empty or not {"origin", "destination", "process"}.issubset(trade.columns) or "region" not in df.columns:
        return df
    # only the rows of a trade link with a side (a merge, not a Python loop: the tables have millions of rows)
    rows = side.notna() & df["process"].isin(set(trade["process"]))
    if rows.any():
        ends = pd.concat(
            [
                trade[["origin", "process"]].rename(columns={"origin": "region"}).assign(end="IN"),
                trade[["destination", "process"]].rename(columns={"destination": "region"}).assign(end="OUT"),
            ],
            ignore_index=True,
        ).drop_duplicates()
        cand = df.loc[rows, ["region", "process"]].assign(end=side[rows]).reset_index()
        ok = cand.merge(ends, on=["region", "process", "end"])["index"]
        df = df[~rows | df.index.isin(ok)]
    # (a fresh index: the callers align masks built before a merge with the merged table)
    return df.reset_index(drop=True)


def _apply_attrib_cond(
    df: DataFrame,
    fi_t: DataFrame | None,
    transforms: list[DataFrame | None] = (),
    processes: DataFrame | None = None,
) -> DataFrame:
    """Veda's Attrib_Cond: keep the matched processes that have records of the attribute in the row's region
    ("-ATTR": that have none), e.g. -PRC_RESID for new technologies only. The records are those of the whole case:
    the data tables and the inserts of every scenario (Kill_CoalPhaseOut2030's CAP_BND counts for the retirements
    of Power_from_JRC-IDEES-2015, which comes before it), as in Veda. A condition on the attribute the row itself
    sets does not see its own workbook's inserts of it (SubRes_00_Nuc-EU_Trans's NCAP_COST of 2020-2050 do not stop
    its "-NCAP_COST" row of 2010); one on another attribute does (Power_from_JRC-IDEES-2015's retirements follow
    its own CAP_BND). A base-year or SubRES transformation file's condition sees the base-year and SubRES data only,
    which Veda has before any scenario (BY_Trans's CUM 0 of the reserves "-COST" is not stopped by
    Scen_FuelPrices_REF2016's COST of Norway's MINOILRSV2)."""
    if fi_t is None or "attrib_cond" not in df.columns or "process" not in df.columns:
        return df
    rows = df["attrib_cond"].notna() & df["process"].notna()
    if not rows.any():
        return df
    names = _times_attribute_names()
    cols = ["attribute", "process", "region"]
    records = [fi_t.reindex(columns=[*cols, "module_type"]).assign(source_filename=pd.NA)]
    for t in transforms:
        if t is not None and {"attribute", "process"}.issubset(t.columns):
            # (conditional rows are not data the conditions see: "-PRC_CAPACT" must not see its own inserts)
            if "attrib_cond" in t.columns:
                t = t[t["attrib_cond"].isna()]
            t = t.reindex(columns=[*cols, "module_type", "module_name", "source_filename"])
            t = t.explode("process", ignore_index=True)
            # a base-year or SubRES transformation file only reaches its module's processes (BY_Trans's "E*")
            if processes is not None and {"module_name", "process"}.issubset(processes.columns):
                declared = processes[["module_name", "process"]].drop_duplicates()
                t = t.merge(declared.assign(declared=True), on=["module_name", "process"], how="left")
                t = t[~t["module_type"].isin({"base", "subres"}) | t["declared"].eq(True)]
            records.append(t[[*cols, "module_type", "source_filename"]])
    records = pd.concat(records, ignore_index=True).dropna(subset=["process"])
    records["attribute"] = records["attribute"].astype(str).str.upper().map(lambda a: names.get(a, a))
    records["process"] = records["process"].astype(str).str.upper()
    having = {}
    df = df.copy()
    for i in df.index[rows]:
        keep = set(df.at[i, "process"])
        # in the row's region (records without a region hold in every region)
        region = df.at[i, "region"] if "region" in df.columns else None
        region = str(region).upper() if isinstance(region, str) else None
        source = df.at[i, "source_filename"] if "source_filename" in df.columns else None
        target = names.get(str(df.at[i, "attribute"]).upper(), str(df.at[i, "attribute"]).upper())
        base = (df.at[i, "module_type"] if "module_type" in df.columns else None) in {"base", "subres"}
        for cond in str(df.at[i, "attrib_cond"]).split(","):
            cond = cond.strip().upper()
            if not cond:
                continue
            attr = names.get(cond.lstrip("-"), cond.lstrip("-"))
            own = source if isinstance(source, str) and attr == target else None
            if (attr, region, own, base) not in having:
                r = records[records["attribute"] == attr]
                if region is not None:
                    r = r[r["region"].isna() | (r["region"].astype(str).str.upper() == region)]
                if own is not None:
                    r = r[r["source_filename"].ne(own).fillna(True).astype(bool)]
                if base:
                    r = r[~r["module_type"].isin({"scen", "trade", "demand"})]
                having[(attr, region, own, base)] = set(r["process"])
            have = having[(attr, region, own, base)]
            keep = keep - have if cond.startswith("-") else keep & have
        df.at[i, "process"] = sorted(keep)
    return df


def _match_wildcards(
    df: DataFrame,
    col_map: dict[str, str],
    dictionary: dict[str, DataFrame],
    result_col: str,
    explode: bool = False,
) -> DataFrame:
    """Match wildcards in the given table using the given process map and dictionary.

    Parameters
    ----------
    df
        Table to match wildcards in.
    col_map
        Mapping of column names to sets.
    dictionary
        Dictionary of process sets to match against.
    result_col
        Name of the column to store the matched results in.
    explode
        Whether to explode the  results_col ('process'/'commodities') column into a long-format table.
        (Default value = False)

    Returns
    -------
        The table with the wildcard columns removed and the results of the wildcard matches added as a
        column named `results_col`
    """
    wild_cols = list(set(df.columns).intersection(col_map.keys()))

    # drop duplicate sets of wildcard columns to save repeated (slow) regex matching.  This makes things much faster.
    unique_filters = df[wild_cols].drop_duplicates().dropna(axis=0, how="all")

    # match all the wildcards columns against the dictionary names
    unique_filters[result_col] = unique_filters.apply(
        lambda row: get_matching_items(row, dictionary, col_map), axis=1
    )

    # Finally we merge the matches back into the original table.
    # This join re-duplicates the duplicate filters dropped above for speed.
    df = (
        df.merge(unique_filters, on=wild_cols, how="left", suffixes=("_old", ""))
        .reset_index(drop=True)
        .drop(columns=wild_cols)
    )

    # Pre-existing 'process' and 'commodity' are handled during renaming.
    # The below should not be necessary, but is left just in case.
    if f"{result_col}_old" in df.columns:
        if not df[f"{result_col}_old"].isna().all():
            logger.warning(
                f"Non-empty existing '{result_col}' column will be overwritten!"
            )
        df = df.drop(columns=[f"{result_col}_old"])

    # And we explode any matches to multiple names to give a long-format table.
    if explode:
        if result_col in df.columns:
            df = df.explode(result_col, ignore_index=True)
        else:
            df[result_col] = None

    # replace NaNs in results_col with None (expected downstream)
    if df[result_col].dtype != object:
        df[result_col] = df[result_col].astype(object)

    # replace NaNs in results_col with None (expected downstream)
    df.loc[df[result_col].isna(), [result_col]] = None

    return df


def query(
    table: DataFrame,
    process: str | list[str] | None,
    commodity: str | list[str] | None,
    attribute: str | None,
    region: str | list[str] | None,
    year: int | list | None,
    limtype: str | list[str] | None,
    val: int | float | None,
    module: str | list[str] | None,
    timeslice: str | list[str] | None = None,
) -> pd.Index:
    query_fields = {
        "process": process,
        "commodity": commodity,
        "attribute": attribute,
        "region": region,
        "year": year,
        "limtype": limtype,
        "value": val,
        "module_name": module,
        "timeslice": timeslice,
    }

    def is_missing(field):
        return pd.isna(field) if not isinstance(field, list) else False

    qs = [
        f"{k} in {v if isinstance(v, list) else [v]}"
        for k, v in query_fields.items()
        if not is_missing(v)
    ]

    query_str = " and ".join(qs)
    row_idx = table.query(query_str).index
    return row_idx


def eval_and_update(table: DataFrame, rows_to_update: pd.Index, new_value: str) -> None:
    """Performs an inplace update of rows `rows_to_update` of `table` with `new_value`,
    which can be a update formula like `*2.3`.
    """
    if isinstance(new_value, str) and new_value[0] in {"*", "+", "-", "/"}:
        # Do not perform arithmetic operations on rows with i/e options
        if "year" in table.columns:
            rows_to_update = rows_to_update.intersection(
                table.index[table["year"] != 0]
            )
        old_values = table.loc[rows_to_update, "value"]
        updated = old_values.astype(float).map(lambda x: eval("x" + new_value))
        table.loc[rows_to_update, "value"] = updated
    else:
        table.loc[rows_to_update, "value"] = new_value


def _remove_invalid_rows(
    df: DataFrame,
    valid_combinations: DataFrame,
    verify_cols: list[str],
    limit_to: dict[str, set] | None = None,
    include_na_dimensions: bool = False,
) -> DataFrame:
    """Remove rows with invalid process / region combination."""
    # Limit verification to specific dimensions
    allow_to_verify = {"process", "commodity", "region", "module_name"}
    wont_verify = set(verify_cols).difference(allow_to_verify)
    verify_cols = list(allow_to_verify.intersection(verify_cols))
    if wont_verify:
        logger.warning(
            f"Verification of {wont_verify} is not supported. Only {verify_cols} will be verified."
        )
    # Index of rows that won't be checked
    keep = pd.RangeIndex(0)
    if limit_to:
        for col, values in limit_to.items():
            if col in df.columns:
                keep = keep.union(df[~df[col].isin(values)].index)
            else:
                logger.warning(f"Column {col} not found in the dataframe.")
    # Don't check rows with empty dimensions
    if not include_na_dimensions:
        keep = keep.union(df[df[verify_cols].isna().any(axis=1)].index)
    # Ensure that valid_combinations has a specific set of columns
    for col in allow_to_verify:
        if col not in valid_combinations.columns:
            valid_combinations[col] = pd.NA
    # Keep only valid combinations of dimensions
    for _, row in valid_combinations.iterrows():
        keep = keep.union(
            query(
                df,
                row["process"],
                row["commodity"],
                None,
                row["region"],
                None,
                None,
                None,
                row["module_name"],
            )
        )

    return df.loc[keep]


def _project_demands(tables: dict[str, DataFrame], base_year: int) -> DataFrame:
    """Generate demand projections based on the data in drvr_allocation, drvr_table, and series tables."""
    # Check if the required tables are present
    if not all(
        tag in tables for tag in [Tag.drvr_allocation, Tag.drvr_table, Tag.series]
    ):
        logger.warning("Missing required tables for demand projection.")
        return pd.DataFrame(data=[])
    series = tables[Tag.series]
    allocation = tables[Tag.drvr_allocation]
    drivers = tables[Tag.drvr_table]
    # Store column names that are neither "driver" nor "value"
    index_cols = [col for col in drivers.columns if col not in {"driver", "value"}]
    series = (
        series[["series_name", "year", "value"]]
        .pivot(index="year", columns="series_name", values="value")
        .reset_index()
    )
    drivers = drivers.pivot(
        index=index_cols, columns="driver", values="value"
    ).reset_index()
    # Merge the drivers and series tables
    series = drivers.merge(series, how="outer", on="year")
    # Convert to the long format
    series = pd.melt(
        series,
        id_vars=index_cols,
        var_name="series_name",
        value_name="value",
    )
    # Prepare for merging with the series table
    allocation = pd.melt(
        allocation[["region", "commodity", "driver", "calibration", "sensitivity"]],
        id_vars=["region", "commodity"],
        var_name="series_type",
        value_name="series_name",
    )
    # Merge the tables on the series_name and region columns
    series = allocation.merge(
        series,
        how="left",
        on=["region", "series_name"],
    )
    # Remove rows with missing values in the "value" column
    series = series.dropna(subset=["value"], axis=0, ignore_index=True)
    # Drop series_name column
    series = series.drop(columns=["series_name"])
    # Remove any duplicates keeping the last occurrence
    series = series.drop_duplicates(keep="last", ignore_index=True)
    # Update the index columns
    index_cols = [col for col in series.columns if col not in {"value", "series_type"}]
    # Pivot the table to get the driver, sensitivity, and calibration values as columns
    series = series.pivot(
        index=index_cols, columns="series_type", values="value"
    ).reset_index()
    # Year column should be integer
    series["year"] = series["year"].astype(int)
    # Create a copy of the series table with only the driver values
    series_copy = series.copy().rename(columns={"year": "year_t-1"})
    # Keep only selected columns
    series_copy = series_copy[
        ["region", "commodity", "year_t-1", "source_filename", "driver"]
    ]
    # Add the previous year column
    series["year_t-1"] = series["year"] - 1
    # Merge the series table with the series_copy table on the region, commodity, and year columns
    series = series.merge(
        series_copy,
        how="left",
        on=["region", "commodity", "year_t-1", "source_filename"],
        suffixes=("", "_t-1"),
    )
    # Remove rows with missing values in the "driver_t-1" column
    series = series.dropna(subset=["driver_t-1"], axis=0, ignore_index=True)
    # Calculated the multipliers to project the demand
    series["multiplier"] = series["calibration"] + series["sensitivity"] * (
        (series["driver"] / series["driver_t-1"]) - 1
    )
    # Drop the unnecessary columns
    series = series.drop(
        columns=["year_t-1", "driver", "driver_t-1", "calibration", "sensitivity"]
    )
    # Multiplier should be a float
    series["multiplier"] = series["multiplier"].astype(float)
    # Make the multiplier cumulative
    series["multiplier"] = (
        series[["region", "commodity", "source_filename", "multiplier"]]
        .groupby(["region", "commodity", "source_filename"])
        .cumprod()
    )
    series["submodule"] = "main"
    # module_name is source_filename without ScenDem_
    series["module_name"] = (
        series["source_filename"].str.upper().str.replace("ScenDem_", "", case=False)
    )
    # Index of demands in the base year
    i = (tables[Tag.fi_t]["year"] == base_year) & (
        tables[Tag.fi_t]["attribute"] == "COM_PROJ"
    )
    base_year_demand = tables[Tag.fi_t][["region", "attribute", "commodity", "value"]][
        i
    ]
    base_year_demand = base_year_demand.drop_duplicates(keep="last", ignore_index=True)

    projected_demands = series.merge(
        base_year_demand,
        how="inner",
        on=["region", "commodity"],
    )
    projected_demands["value"] = (
        projected_demands["value"] * projected_demands["multiplier"]
    )

    return projected_demands.drop(columns="multiplier")


_alias_fixed_index = {
    "EFF": "ACT",
    "EFFICIENCY": "ACT",
    "VDA_EFF": "ACT",
    "ENVACT": "ACT",
    "ENV_ACT": "ACT",
}


def _process_query(
    idx_and_row: tuple[Any, pd.Series], table: DataFrame, tag: Tag
) -> DataFrame | None:
    """Process a single TFM_MIG or TFM_UPD query."""
    # Check whether the tag is as expected. Raise an error if not
    if tag not in {Tag.tfm_mig, Tag.tfm_upd}:
        raise ValueError(f"Unexpected tag {tag.value} in _process_query.")

    _, row = idx_and_row
    if row["module_type"] == "trans":
        source_module = row["module_name"]
    else:
        source_module = row.get("sourcescen")
    rows_to_update = query(
        table,
        row.get("process"),
        row.get("commodity"),
        row["attribute"],
        row.get("region"),
        row.get("year"),
        row.get("limtype"),
        None,
        source_module,
        # a TimeSlice in a TFM_UPD/TFM_MIG row selects the records of that timeslice (as in Veda)
        row.get("timeslice"),
    )
    # Val_Cond: the records whose current value meets the condition ("=2006", "<2010", ">0.001"...)
    condition = _value_condition(row.get("val_cond"))
    if condition is not None and not rows_to_update.empty:
        current = pd.to_numeric(table.loc[rows_to_update, "value"], errors="coerce")
        rows_to_update = rows_to_update[condition(current).fillna(False).to_numpy(dtype=bool)]
    if os.environ.get("XL2TIMES_DEBUG_ATTR", "").upper() == str(row["attribute"]).upper():
        logger.warning(
            f"{tag.value} {row['attribute']} region={row.get('region')} year={row.get('year')}"
            f" module={source_module} processes={str(row.get('process'))[:80]}"
            f" commodities={str(row.get('commodity'))[:80]}: {len(rows_to_update)} records"
        )
    # Veda aliases that fix an index (EFF is ACT_EFF of the activity, ENV_ACT is FLO_EMIS of it) only
    # update records given with an alias fixing the same index (an EFF update leaves the CEFF ones)
    fixed = _alias_fixed_index.get(str(row.get("original_attr", "")).upper())
    if fixed and not rows_to_update.empty and "original_attr" in table.columns:
        same = (
            table.loc[rows_to_update, "original_attr"].astype(str).str.upper().map(_alias_fixed_index)
            == fixed
        )
        rows_to_update = rows_to_update[same.to_numpy()]
    # and a CEFF update leaves the EFF ones (Scen_UC_RSD-COM's COP_HP: the CEFF of "R_ES-SH*ELC*" ground heat pumps
    # does not change the base-year heat pumps' EFF of 3)
    elif (
        str(row.get("original_attr", "")).upper() in {"CEFF", "CEFF-I", "CEFF-O", "CEFFICIENCY"}
        and not rows_to_update.empty
        and "original_attr" in table.columns
    ):
        activity = (
            table.loc[rows_to_update, "original_attr"].astype(str).str.upper().map(_alias_fixed_index) == "ACT"
        )
        rows_to_update = rows_to_update[~activity.to_numpy()]
    if rows_to_update.empty:
        logger.info(f"A {tag.value} row generated no records.")
        return None

    new_rows = table.loc[
        rows_to_update
    ].copy()  # Create a copy to avoid SettingWithCopyWarning

    if tag == Tag.tfm_mig:
        # Modify values in all '*2' columns
        for c, v in row.items():
            # only the target columns that are given (NaN in an empty Year2/Attribute2... column)
            given = isinstance(v, list) or (v is not None and not pd.isna(v))
            if str(c).endswith("2") and given and str(c)[:-1] in new_rows.columns:
                new_rows.loc[:, str(c)[:-1]] = v

    # Evaluate 'value' column based on existing values
    eval_and_update(
        new_rows,
        rows_to_update,
        str(row["value"]) if tag == Tag.tfm_mig else row["value"],
    )
    # In case more than one data module is present in the table, select the one with the highest index.
    # TODO: The below code is commented out because it needs to be more sophisticated.
    # if new_rows["module_name"].nunique() > 1:
    #     indices = {
    #         model.data_modules.index(x)
    #         for x in new_rows["module_name"].unique()
    #         }
    #     new_rows = new_rows[
    #         new_rows["module_name"] == model.data_modules[max(indices)]
    #         ]
    new_rows["source_filename"] = row["source_filename"]
    new_rows["module_name"] = row["module_name"]
    new_rows["module_type"] = row["module_type"]
    new_rows["submodule"] = row["submodule"]
    return new_rows


def _process_query_chunk(
    queries: DataFrame, table: DataFrame, tag: Tag
) -> list[DataFrame | None]:
    return [_process_query(q, table, tag) for q in queries.iterrows()]


def _generate_new_records(
    table: DataFrame, updates: DataFrame, tag: Tag, data_module: str
) -> list[DataFrame]:
    """Generate new records based on the given updates in TFM_UPD and TFM_MIG."""
    # Check whether the tag is as expected. Raise an error if not
    if tag not in {Tag.tfm_mig, Tag.tfm_upd}:
        raise ValueError(f"Unexpected tag {tag.value} in _generate_new_records.")

    results = []
    # Heuristic for deciding when to process in parallel
    n_workers = worker_count()
    if len(updates) > 100 and n_workers > 1:
        # Process queries in parallel using ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            actual_n_workers = executor._max_workers  # pyright: ignore
            # Split queries into chunks based on worker count
            chunk_size = max(1, len(updates) // actual_n_workers)
            chunks = [
                updates.iloc[i : i + chunk_size]
                for i in range(0, len(updates), chunk_size)
            ]

            # Submit all tasks and tag each future with its chunk index
            future_info = {
                executor.submit(_process_query_chunk, chunk, table, tag): (
                    i,
                    len(chunk),
                )
                for i, chunk in enumerate(chunks)
            }
            results += [None] * len(future_info)
            with tqdm(
                total=len(updates),
                desc=f"Applying transformations concurrently from {tag.value} in {data_module}",
            ) as pbar:
                for f in as_completed(future_info):
                    idx, chunk_len = future_info[f]
                    results[idx] = f.result()
                    pbar.update(chunk_len)

            new_tables = [
                t for r in results if r is not None for t in r if t is not None
            ]
    else:
        # Process sequentially
        for q in tqdm(
            updates.iterrows(),
            total=len(updates),
            desc=f"Applying transformations from {tag.value} in {data_module}",
        ):
            results.append(_process_query(q, table, tag))
        new_tables = [t for t in results if t is not None]

    return new_tables


def _filter_by_attribute_values(df: DataFrame, i, fi_t: DataFrame) -> None:
    """Restrict the processes of row i to those with a record of its Attrib_Cond attribute, in its region, whose
    value meets its Val_Cond. A row of commodities only keeps them all: Veda puts REN_Accounting's COM_TAXNET
    (COM_PROJ >0.001) on every demand of its Cset, also those whose projection is 0 in every year."""
    if not isinstance(df.at[i, "process"] if "process" in df.columns else None, list):
        return
    names = _times_attribute_names()
    attr = str(df.at[i, "attrib_cond"]).strip().upper()
    attr = names.get(attr, attr)
    condition = _value_condition(df.at[i, "val_cond"])
    records = fi_t[fi_t["attribute"].astype(str).str.upper() == attr]
    if "region" in df.columns and pd.notna(df.at[i, "region"]):
        records = records[records["region"] == df.at[i, "region"]]
    values = pd.to_numeric(records["value"], errors="coerce")
    records = records[condition(values).fillna(False).to_numpy(dtype=bool)]
    have = set(records["process"].dropna().astype(str).str.upper())
    df.at[i, "process"] = [x for x in df.at[i, "process"] if str(x).upper() in have]


_comparisons = {
    "<=": lambda s, x: s <= x,
    ">=": lambda s, x: s >= x,
    "<>": lambda s, x: s != x,
    "=": lambda s, x: s == x,
    "<": lambda s, x: s < x,
    ">": lambda s, x: s > x,
}


def _value_condition(cond):
    """Veda's Val_Cond as a test on a series of values: "=2006" (or 2006), "<2010", ">=0.5", "<>0"...
    None when there is no condition."""
    if cond is None or isinstance(cond, list) or pd.isna(cond):
        return None
    text = str(cond).strip()
    op = next((o for o in _comparisons if text.startswith(o)), "=")
    number = text[len(op) :].strip() if text.startswith(op) else text
    try:
        x = float(number)
    except ValueError:
        logger.warning(f"Val_Cond {cond!r} not supported, no record selected")
        return lambda s: pd.Series(False, index=s.index)
    return lambda s: _comparisons[op](s, x)


_commodity_columns = [
    "commodity",
    "commodity-in",
    "commodity-out",
    "commodity-in-aux",
    "commodity-out-aux",
]


def _with_effective_commodity(
    config: Config, df: DataFrame, start_year: int | None = None
) -> DataFrame:
    """The table with "commodity" filled, where missing, from the column that gives the commodity of each
    record's attribute (INPUT: commodity-in, OUTPUT: commodity-out...), and a missing year as the start
    year, so that a Cset or a Year in TFM_UPD/TFM_MIG matches the records as in Veda."""
    if start_year is not None and "year" in df.columns:
        df = df.assign(year=df["year"].fillna(start_year))
    if "original_attr" not in df.columns:
        return df
    com = df["commodity"].copy() if "commodity" in df.columns else pd.Series(pd.NA, index=df.index)
    defaults = config.veda_attr_defaults.get("cg", {})
    missing = com.isna()
    for attr in df.loc[missing, "original_attr"].dropna().unique():
        cols = [
            c
            for c in defaults.get(str(attr).upper(), [])
            if c in _commodity_columns and c in df.columns
        ]
        i = missing & (df["original_attr"] == attr)
        for c in cols:
            fill = i & com.isna()
            com[fill] = df.loc[fill, c]
    return df.assign(commodity=com)


def apply_transform_tables(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Include data from transformation tables (excl. availability)."""
    # Create a dictionary of processes/commodities indexed by module name
    obj_by_module = dict()
    obj_by_module["process"] = (
        model.processes.groupby("module_name")["process"].agg(set).to_dict()
    )
    obj_by_module["commodity"] = (
        model.commodities.groupby("module_name")["commodity"].agg(set).to_dict()
    )
    # Create a dictionary of processes/commodities available in addtion to those declared in a module
    obj_suppl = dict()
    obj_suppl["process"] = set()
    obj_suppl["commodity"] = (
        obj_by_module["commodity"]
        .get("BASE", set())
        .union(obj_by_module["commodity"].get("SYSSETTINGS", set()))
    )
    # The data modules of the trade workbooks (ScenTrade_*)
    trade_modules = set(
        model.processes.loc[model.processes["module_type"] == "trade", "module_name"]
    ) | set(model.commodities.loc[model.commodities["module_type"] == "trade", "module_name"])
    # Create sets attributes that require a process/commodity index
    attr_with_obj = {
        obj: config.attr_by_type[obj].union(config.attr_by_type["flow"])
        for obj in ["process", "commodity"]
    }
    # Create a dictionary of valid region/process and region/commodity combinations
    obj_region = dict()
    obj_region["process"] = model.processes[["region", "process"]].drop_duplicates()
    obj_region["commodity"] = model.commodities[
        ["region", "commodity"]
    ].drop_duplicates()

    if Tag.tfm_comgrp in tables:
        table = model.commodity_groups
        updates = tables[Tag.tfm_comgrp].filter(table.columns, axis=1)
        commodity_groups = pd.concat([table, updates], ignore_index=True)
        commodity_groups = commodity_groups.explode("commodity", ignore_index=True)
        commodity_groups = commodity_groups.drop_duplicates()
        commodity_groups.loc[commodity_groups["gmap"].isna(), ["gmap"]] = True
        model.commodity_groups = commodity_groups.dropna()

    for data_module in model.data_modules:
        if data_module == "DEMAND":
            projected_demands = _project_demands(tables, model.start_year)
            if not projected_demands.empty:
                tables[Tag.fi_t] = pd.concat(
                    [tables[Tag.fi_t], projected_demands], ignore_index=True
                )
            # Continue with the next data module
            continue
        # A list to hold dataframes of generated records
        generated_records = []
        if (
            Tag.tfm_dins in tables
            and data_module in tables[Tag.tfm_dins]["module_name"].unique()
        ):
            table = tables[Tag.fi_t]
            index = tables[Tag.tfm_dins]["module_name"] == data_module
            updates = tables[Tag.tfm_dins][index].filter([*table.columns, "trade_side", "pset_ci_regional"], axis=1)
            generated_records.append(updates)
        if (
            Tag.tfm_ins in tables
            and data_module in tables[Tag.tfm_ins]["module_name"].unique()
        ):
            table = tables[Tag.fi_t]
            index = tables[Tag.tfm_ins]["module_name"] == data_module
            inserts = tables[Tag.tfm_ins][index]
            if "val_cond" in inserts.columns and "attrib_cond" in inserts.columns:
                # Attrib_Cond with Val_Cond: insert for the items whose values of that attribute meet the
                # condition (e.g. COM_TAXNET on the demands with COM_PROJ > 0.001)
                both = inserts["val_cond"].notna() & inserts["attrib_cond"].notna()
                if both.any():
                    inserts = inserts.copy()
                    for i in inserts.index[both]:
                        _filter_by_attribute_values(inserts, i, table)
                    inserts.loc[both, "val_cond"] = pd.NA
            if "val_cond" in inserts.columns and inserts["val_cond"].notna().any():
                # Val_Cond (e.g. "=2006"): the value replaces the records that have that value, as an update
                # (the year filled in by default is no condition: the records of any year)
                conditional = inserts[inserts["val_cond"].notna()].assign(year=pd.NA)
                inserts = inserts[inserts["val_cond"].isna()]
                new_tables = _generate_new_records(
                    _with_effective_commodity(config, table, model.start_year),
                    conditional,
                    Tag.tfm_upd,
                    data_module,
                )
                if new_tables:
                    generated_records.append(pd.concat(new_tables, ignore_index=True))
            updates = inserts.filter([*table.columns, "top_check", "trade_side", "pset_ci_regional"], axis=1)
            generated_records.append(updates)

        if (
            Tag.tfm_ins_txt in tables
            and data_module in tables[Tag.tfm_ins_txt]["module_name"].unique()
        ):
            index = tables[Tag.tfm_ins_txt]["module_name"] == data_module
            updates = tables[Tag.tfm_ins_txt][index]

            # TFM_INS-TXT: expand row by wildcards, query FI_PROC/COMM for matching rows,
            # evaluate the update formula, and inplace update the rows
            for _, row in tqdm(
                updates.iterrows(),
                total=len(updates),
                desc=f"Applying transformations from {Tag.tfm_ins_txt.value} in {data_module}",
            ):
                if row.get("commodity") is not None:
                    table = model.commodities
                elif row.get("process") is not None:
                    table = model.processes
                else:
                    # a row whose wildcards match no process or commodity of this case (e.g. defined only in a
                    # workbook the case does not include): Veda skips it with a warning
                    logger.warning(f"{Tag.tfm_ins_txt.value} row matches no process or commodity: {dict(row)}")
                    continue

                # Query for rows with matching process/commodity and region
                rows_to_update = query(
                    table,
                    row.get("process"),
                    row.get("commodity"),
                    None,
                    row.get("region"),
                    None,
                    None,
                    None,
                    None,
                )
                # Overwrite (inplace) the column given by the attribute (translated by attr_prop)
                # with the value from row
                # E.g. if row['attribute'] == 'PRC_TSL' then we overwrite 'tslvl'
                if row["attribute"] not in attr_prop:
                    logger.warning(
                        f"Unknown attribute {row['attribute']}, skipping update."
                    )
                else:
                    table.loc[rows_to_update, attr_prop[row["attribute"]]] = row[
                        "value"
                    ]

        if (
            Tag.tfm_upd in tables
            and data_module in tables[Tag.tfm_upd]["module_name"].unique()
        ):
            index = tables[Tag.tfm_upd]["module_name"] == data_module
            updates = tables[Tag.tfm_upd][index]
            table = _with_effective_commodity(config, tables[Tag.fi_t], model.start_year)

            new_tables = _generate_new_records(table, updates, Tag.tfm_upd, data_module)

            if new_tables:
                generated_records.append(pd.concat(new_tables, ignore_index=True))

        if (
            Tag.tfm_mig in tables
            and data_module in tables[Tag.tfm_mig]["module_name"].unique()
        ):
            index = tables[Tag.tfm_mig]["module_name"] == data_module
            updates = tables[Tag.tfm_mig][index]
            table = _with_effective_commodity(config, tables[Tag.fi_t], model.start_year)

            new_tables = _generate_new_records(table, updates, Tag.tfm_mig, data_module)

            if new_tables:
                generated_records.append(pd.concat(new_tables, ignore_index=True))

        generated_records = [g for g in generated_records if not g.empty]
        if generated_records:
            module_data = pd.concat(generated_records, ignore_index=True)
            # the workbooks of a module in their order (Veda: ScenTrade_02 after ScenTrade_01, whatever the
            # table types), the table types in theirs within a workbook
            if "source_filename" in module_data.columns:
                order = {Path(f).stem.upper(): i for i, f in enumerate(model.files)}
                position = module_data["source_filename"].map(
                    lambda f: order.get(Path(str(f)).stem.upper(), -1)
                )
                module_data = module_data.iloc[
                    position.sort_values(kind="stable").index
                ].reset_index(drop=True)
            module_type = module_data["module_type"].iloc[0]
            # Explode process and commodity columns and remove invalid rows
            for obj in {"process", "commodity"}.intersection(module_data.columns):
                module_data = module_data.explode(obj, ignore_index=True)
                if obj == "process":
                    module_data = _keep_trade_side(module_data, model.trade)
                    module_data = _keep_regional_inputs(module_data, model.topology, model.trade)
                # Index of rows with relevant attributes
                i = module_data["attribute"].isin(attr_with_obj[obj])
                # Create an index to control which rows to drop
                drop = pd.Series(False, index=module_data.index)
                # Exclude NA values, they may be populated later on
                i = i & module_data[obj].notna()
                if module_type in {"base", "subres"}:
                    valid_objs = (
                        obj_by_module[obj].get(data_module, set()).union(obj_suppl[obj])
                    )
                    # Rows with illegal process/commodity names in the module
                    drop = drop | (~module_data[obj].isin(valid_objs) & i)
                elif module_type == "trade":
                    # a trade scenario (ScenTrade_02_TradeParameters) sets data of the links declared in the
                    # trade-links workbook: any trade module's objects are legal, as in Veda
                    valid_objs = set().union(
                        *(objs for m, objs in obj_by_module[obj].items() if m in trade_modules),
                        obj_suppl[obj],
                    )
                    # Rows with illegal process/commodity names in the module
                    drop = drop | (~module_data[obj].isin(valid_objs) & i)
                # Remove rows with invalid process/region and commodity/region combinations
                module_data = module_data.merge(
                    obj_region[obj], on=["region", obj], how="left", indicator=True
                )
                drop = drop | (i & (module_data["_merge"] == "left_only"))
                module_data = module_data[~drop].drop(columns="_merge")

            module_data = module_data.drop(columns=["trade_side", "pset_ci_regional"], errors="ignore")
            module_data = _apply_top_check(config, module_data, model.topology)
            if not module_data.empty:
                tables[Tag.fi_t] = pd.concat(
                    [tables[Tag.fi_t], module_data], ignore_index=True
                )

    return tables


def _apply_top_check(
    config: Config, df: DataFrame, topology: DataFrame
) -> DataFrame:
    """Veda's TOP_CHECK column of transformation tables (I, O or A): keep a record only for the
    process/commodity pairs present in the topology in that direction, instead of the full cross product
    of the matched processes and commodities."""
    if "top_check" not in df.columns:
        return df
    cols = ["region", "process", "commodity"]
    if not set(cols) <= set(df.columns):
        return df.drop(columns="top_check")
    check = df["top_check"].fillna("").astype(str).str.strip().str.upper()
    drop = pd.Series(False, index=df.index)
    for code, ios in top_check_map.items():
        # any attribute with a process and a commodity (incl. those indexed by a group, e.g. ACT_EFF)
        i = (check == code) & df["process"].notna() & df["commodity"].notna()
        if not i.any():
            continue
        topo = topology.loc[topology["io"].isin(ios), cols].drop_duplicates()
        found = (
            df.loc[i, cols]
            .reset_index()
            .merge(topo, on=cols, how="left", indicator=True)
            .set_index("index")["_merge"]
        )
        drop[found.index[found == "left_only"]] = True
    return df[~drop].drop(columns="top_check")


def explode_process_commodity_cols(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Explodes the process and commodity columns in the tables that contain them as
    lists after process_wildcards.

    We store wildcard matches for these columns as lists and explode them late here for performance
    reasons - to avoid row-wise processing that would otherwise need to iterate over very long tables.
    """
    for tag, dataframe in tables.items():
        df = dataframe
        if "process" in df.columns:
            df = df.explode("process", ignore_index=True)
        if "commodity" in df.columns:
            df = df.explode("commodity", ignore_index=True)
        if "other_indexes" in df.columns:
            df = df.explode("other_indexes", ignore_index=True)
        tables[tag] = df
    return tables


def process_time_slices(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    def timeslices_table(
        table: EmbeddedXlTable,
        regions: list,
        result: list[EmbeddedXlTable],
    ):
        # User-specified timeslices (ordered)
        user_ts_levels = ["SEASON", "WEEKLY", "DAYNITE"]

        # Ensure that all timeslice levels are uppercase
        timeslices = {
            str(col).upper(): list(values.unique())
            for col, values in table.dataframe.items()
        }

        # Ensure that timeslices keys contain all user-specified levels
        for ts_level in user_ts_levels:
            if ts_level not in timeslices.keys():
                timeslices[ts_level] = list()

        # Remove ANNUAL if it is the only entry in SEASON
        if (
            len(timeslices["SEASON"]) == 1
            and timeslices["SEASON"][0].upper() == "ANNUAL"
        ):
            timeslices["SEASON"] = list()

        # Create a dataframe containing regions and timeslices
        reg_ts = pd.DataFrame({"region": regions})
        for ts_level in user_ts_levels:
            if timeslices[ts_level]:
                reg_ts = reg_ts.merge(
                    pd.DataFrame({ts_level: timeslices[ts_level]}), how="cross"
                )

        # Include expanded names of timeslices in the dataframe
        ncols = len(reg_ts.columns)
        if ncols > 2:
            for i in range(2, ncols):
                reg_ts.iloc[:, i] = reg_ts.iloc[:, i - 1] + reg_ts.iloc[:, i]

        ts_groups = pd.merge(
            pd.DataFrame({"region": regions}),
            pd.DataFrame({"tslvl": ["ANNUAL"], "ts": ["ANNUAL"]}),
            how="cross",
        )

        if ncols > 1:
            ts_groups = pd.concat(
                [
                    ts_groups,
                    pd.melt(
                        reg_ts,
                        id_vars=["region"],
                        var_name="tslvl",
                        value_name="ts",
                    ),
                ]
            )

        # Generate timeslice map
        ts_maps = pd.DataFrame([], columns=["region", "parent", "timeslicemap"])
        if ncols > 2:
            ts_maps = pd.concat(
                [
                    ts_maps,
                    reg_ts.iloc[:, [0, 1, 2]].rename(
                        columns={
                            reg_ts.columns[1]: "parent",
                            reg_ts.columns[2]: "timeslicemap",
                        }
                    ),
                ]
            )

            if ncols == 4:
                ts_maps = pd.concat(
                    [
                        ts_maps,
                        reg_ts.iloc[:, [0, 1, 3]].rename(
                            columns={
                                reg_ts.columns[1]: "parent",
                                reg_ts.columns[3]: "timeslicemap",
                            }
                        ),
                    ]
                )
                ts_maps = pd.concat(
                    [
                        ts_maps,
                        reg_ts.iloc[:, [0, 2, 3]].rename(
                            columns={
                                reg_ts.columns[2]: "parent",
                                reg_ts.columns[3]: "timeslicemap",
                            }
                        ),
                    ]
                )

            ts_maps = ts_maps.drop_duplicates(keep="first")
            ts_maps = ts_maps.sort_values(by=list(ts_maps.columns))

        model.ts_map = DataFrame(ts_maps).dropna(ignore_index=True)
        model.ts_tslvl = DataFrame(ts_groups).dropna(ignore_index=True)

    result = []

    # TODO: Timeslices can differ from region to region
    regions = list(model.internal_regions)

    for table in tables:
        if table.tag != Tag.time_slices:
            result.append(table)
        else:
            timeslices_table(table, regions, result)

    return result


def convert_to_string(tables: dict[str, DataFrame]) -> dict[str, DataFrame]:
    def convert(x: Any) -> str:
        if isinstance(x, float):
            if x.is_integer():
                return str(int(x))
            else:
                return f"{x:.10g}"
        return str(x)

    for key, value in tables.items():
        tables[key] = value.map(convert)
    return tables


def convert_aliases(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Ensure TIMES names for all attributes."""
    replacement_dict = {}
    for k, v in config.veda_attr_defaults["aliases"].items():
        for alias in v:
            replacement_dict[alias] = k

    for table_type, df in tables.items():
        if "attribute" in df.columns:
            df["original_attr"] = df["attribute"]
            tables[table_type] = df.replace({"attribute": replacement_dict})

    return tables


top_check_map = {
    "A": {"IN", "OUT"},
    "I": {"IN"},
    "O": {"OUT"},
}


def verify_uc_topology(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Verify if region / process / commodity in UC_T are present in the topology.
    Remove rows with invalid region/process or region/commodity combinations.
    """
    if Tag.uc_t not in tables:
        return tables

    df = tables[Tag.uc_t]
    # trade processes' flows: an export takes its commodity in the origin region, an import gives it in the
    # destination region (UC_IRE terms on the links)
    trade = model.trade
    trade_topology = pd.concat(
        [
            pd.DataFrame({"region": trade["origin"], "process": trade["process"], "commodity": trade["in"], "io": "IN"}),
            pd.DataFrame({"region": trade["destination"], "process": trade["process"], "commodity": trade["out"], "io": "OUT"}),
        ],
        ignore_index=True,
    )
    # emissions of commodity-based factors (VDA_EMCB: TRACO2N per unit of TRADST): every process consuming the
    # fuel emits them (the ESR target's -1 x bunkers' TRACO2N term)
    emitted = pd.DataFrame(columns=["region", "process", "commodity", "io"])
    fit = tables.get(Tag.fi_t)
    if fit is not None and {"attribute", "commodity", "other_indexes", "region"}.issubset(fit.columns):
        emcb = fit.loc[fit["attribute"] == "VDA_EMCB", ["region", "commodity", "other_indexes"]]
        emcb = emcb.dropna(subset=["commodity", "other_indexes"]).drop_duplicates()
        everywhere = emcb[emcb["region"].isna()].drop(columns="region").merge(
            pd.DataFrame({"region": sorted(model.internal_regions)}), how="cross"
        )
        emcb = pd.concat([emcb.dropna(subset=["region"]), everywhere], ignore_index=True)
        consumers = model.topology.loc[
            model.topology["io"] == "IN", ["region", "process", "commodity"]
        ].drop_duplicates()
        emitted = (
            consumers.merge(emcb, on=["region", "commodity"])
            .drop(columns="commodity")
            .rename(columns={"other_indexes": "commodity"})
            .assign(io="OUT")
            .drop_duplicates()
        )
    topology = pd.concat(
        [model.topology, model.implied_topology, trade_topology, emitted], ignore_index=True
    )
    result = []
    items_in_region = {
        "process": model.processes.groupby(["region"], as_index=False).agg(
            {"process": list}
        )[["region", "process"]],
        "commodity": model.commodities.groupby(["region"], as_index=False).agg(
            {"commodity": list}
        )[["region", "commodity"]],
    }
    relevant_attrs = {
        "process": config.attr_by_type["process"].union(config.attr_by_type["flow"]),
        "commodity": config.attr_by_type["commodity"].union(
            config.attr_by_type["flow"]
        ),
    }
    # Explode process/commodity columns and remove any row with invalid region/process or region/commodity combination.
    for col in {"process", "commodity"}.intersection(df.columns):
        df = df.explode(col, ignore_index=True)
        if col == "process":
            df = _keep_trade_side(df, model.trade)
        df = _remove_invalid_rows(
            df,
            items_in_region[col],
            ["region", col],
            limit_to={"attribute": relevant_attrs[col]},
        )
    # Proceed with topology verification
    cols = ["region", "process", "commodity"]
    requested_checks = df["top_check"].unique()
    i_verify_attrs = df["attribute"].isin(config.attr_by_type["flow"])
    checked = pd.Series(False, index=df.index)
    for check in requested_checks:
        i = (df["top_check"] == check) & i_verify_attrs
        if any(i) and check in top_check_map:
            specific_topology = topology[cols][
                topology["io"].isin(top_check_map[check])
            ].drop_duplicates()
            result.append(df[i].merge(specific_topology, on=cols, how="inner"))
            checked = checked | i

    if result:
        if any(~checked):
            result.append(df[~checked])
        df = pd.concat(result).sort_index()

    tables[Tag.uc_t] = df

    return tables


def add_uc_dummies(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Veda's UC dummies: for each user constraint and region, a positive (<UC>_) and a negative (<UC>-)
    commodity imported by IMPDUCZ, entering the LHS with +1 / -1 in the start year, so that a UC can be
    relaxed. IMPDUCZ has no activity cost unless the model gives it one."""
    ucs = model.user_constraints
    if not config.include_dummy_imports or ucs.empty or Tag.uc_t not in tables:
        return tables
    ucs = ucs[["name", "region"]].dropna().drop_duplicates()
    ucs = ucs[ucs["region"].isin(model.internal_regions)]
    parts = []
    for sign, suffix, label in ((1.0, "_", "Positive"), (-1.0, "-", "Negative")):
        part = ucs.assign(
            commodity=ucs["name"] + suffix,
            value=sign,
            description=f"{label} dummy var for UC: " + ucs["name"],
        )
        parts.append(part)
    dummies = pd.concat(parts, ignore_index=True)
    # the commodities are declared in every region (as Veda does), used in the UC's regions
    commodities = (
        dummies[["commodity", "description"]]
        .drop_duplicates()
        .merge(pd.DataFrame({"region": sorted(model.internal_regions)}), how="cross")
        .assign(csets="NRG", unit="UCU")
    )
    model.commodities = pd.concat([model.commodities, commodities], ignore_index=True)
    # each its own commodity group, as create_model_cgs (already run) does for the others: COM_GRP holds them
    single_cgs = commodities[["region", "commodity"]].assign(
        commoditygroup=commodities["commodity"], gmap=False
    )
    model.commodity_groups = pd.concat(
        [model.commodity_groups, single_cgs], ignore_index=True
    ).drop_duplicates(ignore_index=True)
    trade = pd.DataFrame(
        {
            "origin": "IMPEXP",
            "in": dummies["commodity"],
            "destination": dummies["region"],
            "out": dummies["commodity"],
            "process": "IMPDUCZ",
        }
    )
    model.trade = pd.concat([model.trade, trade], ignore_index=True)
    uc_ire = pd.DataFrame(
        {
            "uc_n": dummies["name"],
            "side": "LHS",
            "region": dummies["region"],
            "year": model.start_year,
            "process": "IMPDUCZ",
            "commodity": dummies["commodity"],
            "timeslice": "ANNUAL",
            "other_indexes": "IMP",
            "attribute": "UC_IRE",
            "value": dummies["value"],
        }
    )
    tables[Tag.uc_t] = pd.concat([tables[Tag.uc_t], uc_ire], ignore_index=True)
    return tables


def assign_model_attributes(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Assign model attributes to the model."""
    model.attributes = tables[Tag.fi_t]
    # Also ssign UC attributes if present
    if Tag.uc_t in tables.keys():
        df = tables[Tag.uc_t].copy()
        # Expand timeslice levels for UC attributes that require timeslices
        df_attrs = set(df["attribute"].unique())
        # Check if any UC attributes that require timeslices are present
        ts_uc_attrs = {
            attr.times_name
            for attr in config.times_xl_maps
            if attr.times_name in df_attrs and "TS" in attr.times_cols
        }
        if ts_uc_attrs:
            # Index of rows with UC attributes that require timeslices, but specify timeslice levels instead
            index = df["attribute"].isin(ts_uc_attrs) & ~df["timeslice"].isin(
                set(model.ts_tslvl["ts"].unique())
            )
            if any(index):
                # Create a list of timeslices for each region / timeslice level combination
                ts_list = (
                    model.ts_tslvl.groupby(["region", "tslvl"]).agg(set).reset_index()
                )
                df["tslvl"] = df["timeslice"]
                df = df.merge(ts_list, on=["region", "tslvl"], how="left")
                df.loc[index, "timeslice"] = df["ts"][index]
                df = df.drop(columns=["tslvl", "ts"])
                # Explode timeslice column
                df = df.explode("timeslice", ignore_index=True)
        model.uc_attributes = df

    return tables


def resolve_remaining_cgs(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Resolve commodity group names in model.attributes specified as commodity type.

    Supplement model.commodity_groups with resolved commodity groups.
    """
    if not model.attributes.empty:
        i = model.attributes["cg"].isin(default_pcg_suffixes)
        if any(i):
            # Store processes with unresolved commodity groups
            check_cgs = model.attributes.loc[
                i, ["region", "process", "cg"]
            ].drop_duplicates(ignore_index=True)
            # Resolve commodity group names in model.attribues
            model.attributes.loc[i, "cg"] = (
                model.attributes["process"].astype(str)
                + "_"
                + model.attributes["cg"].astype(str)
            )
            # TODO: Combine with above to avoid repetition
            check_cgs["commoditygroup"] = (
                check_cgs["process"].astype(str) + "_" + check_cgs["cg"].astype(str)
            )
            check_cgs["csets"] = check_cgs["cg"].str[:3]
            check_cgs["io"] = check_cgs["cg"].str[3:]
            check_cgs["io"] = check_cgs["io"].replace({"I": "IN", "O": "OUT"})
            check_cgs = check_cgs.drop(columns="cg")
            check_cgs = check_cgs.merge(
                model.topology[
                    ["region", "process", "commodity", "csets", "io"]
                ].drop_duplicates(),
                how="left",
            )
            check_cgs["gmap"] = True
            check_cgs = pd.concat(
                [
                    model.commodity_groups,
                    check_cgs[["region", "commodity", "commoditygroup", "gmap"]],
                ],
                ignore_index=True,
            )
            model.commodity_groups = check_cgs.drop_duplicates().dropna()

    return tables


def enforce_availability(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Include information on process availability by region in model topology,
    model processes, and the fi_t table.
    """
    if Tag.tfm_ava in tables:
        modules_with_ava = set(tables[Tag.tfm_ava]["module_name"])
        df = tables[Tag.tfm_ava].explode("process", ignore_index=True)
        # Ensure valid combinations of process / module_name
        df = df.merge(
            model.processes[["process", "module_name"]].drop_duplicates(),
            how="inner",
            on=["process", "module_name"],
        )
        # Update tfm_ava
        tables[Tag.tfm_ava] = df
        # Overwrite with the last value for each process/region pair
        df = df.drop_duplicates(
            subset=[col for col in df.columns if col != "value"], keep="last"
        )
        # Remove rows with zero value
        df = df[~(df["value"] == 0)]
        # Group back processes with multiple values
        df = df.groupby(
            [col for col in df.columns if col != "process"], as_index=False
        ).agg({"process": list})[df.columns]
        # Remove invalid rows from processes, fi_t, and topology
        verify_cols = ["region", "process", "module_name"]
        model.processes = _remove_invalid_rows(
            model.processes, df, verify_cols, limit_to={"module_name": modules_with_ava}
        ).reset_index(drop=True)
        tables[Tag.fi_t] = _remove_invalid_rows(
            tables[Tag.fi_t],
            df,
            verify_cols,
            limit_to={"module_name": modules_with_ava},
        ).reset_index(drop=True)
        # and the module's own flows: a process also declared elsewhere (ICLSTDPRO01, in the base year and in
        # SubRES_10 with ICLHTH -> SYNH2CT, made unavailable there) keeps only the flows of its other declaration
        model.topology = _remove_invalid_rows(
            model.topology.reset_index(drop=True),
            df,
            verify_cols,
            limit_to={"module_name": modules_with_ava},
        ).reset_index(drop=True)
        # TODO: should be unnecessary if model.processes is updated early enough
        # Remove topology rows that contain region/process combinations not in model processes
        model.topology = pd.merge(
            model.topology,
            model.processes[["region", "process"]].drop_duplicates(),
            on=["region", "process"],
            how="inner",
        )

    return tables


def apply_prccomemi(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """FLO_EMIS from ~PRCCOMEMI tables, as Veda does: in the start year, for each process matching the
    TechName pattern and each input commodity of that process with a factor in the table."""
    if Tag.prccomemi not in tables:
        return tables
    emi = tables.pop(Tag.prccomemi)
    emi = emi.dropna(subset=["pset_pn", "commodity", "value"])
    if emi.empty:
        return tables
    processes = df_indexed_by_col(model.processes[["process"]], "process")
    inputs = model.topology.loc[
        model.topology["io"] == "IN", ["region", "process", "commodity"]
    ].drop_duplicates()
    inputs = inputs.rename(columns={"commodity": "cg"})
    rows = []
    for pattern, df in emi.groupby("pset_pn"):
        matched = filter_by_pattern(processes, str(pattern).upper())
        found = inputs[inputs["process"].isin(matched)].merge(df, on="cg")
        keep = ["region", "process", "cg", "commodity", "value", "source_filename"]
        rows.append(found.reindex(columns=keep))
    if not rows:
        return tables
    fi_t = tables[Tag.fi_t]
    flo_emis = pd.concat(rows, ignore_index=True).assign(
        attribute="FLO_EMIS",
        original_attr="FLO_EMIS",
        year=model.start_year,
        timeslice="ANNUAL",
        module_name="BASE",
        module_type="base",
    )
    flo_emis["source_filename"] = flo_emis["source_filename"].fillna("")
    flo_emis["value"] = pd.to_numeric(flo_emis["value"], errors="coerce")
    flo_emis = flo_emis.dropna(subset=["value"]).reindex(columns=fi_t.columns)
    tables[Tag.fi_t] = pd.concat([fi_t, flo_emis], ignore_index=True)
    return tables


def generate_implied_topology(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Generate implied topology i.e., niether part of model.topology nor model.trade."""
    # Only done for FLO_EMIS at the moment and is oversimplified.
    # TODO: Generalize for other relevant attributes and improve the logic.
    source = tables[Tag.fi_t]
    i = source["attribute"] == "FLO_EMIS"
    if any(i):
        df = source[i]
        df = df[["region", "process", "commodity"]].drop_duplicates()
        # Only keep those commodities that are ENV
        i_env = model.commodities["csets"] == "ENV"
        df = df.merge(
            model.commodities.loc[i_env, ["region", "commodity"]].drop_duplicates()
        )
        df["io"] = "OUT"
        # Exclude any existing entries in model.topology
        df = df.merge(model.topology, how="left", indicator=True)
        df = df[["region", "process", "commodity", "io"]][df["_merge"] == "left_only"]
        model.implied_topology = df.reset_index(drop=True)

    return tables


def complete_processes(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Generate processes based on trade links if not defined elsewhere."""
    # Dataframe with region, process and commodity columns (no trade direction)
    cols_in = ["origin", "process", "in"]
    cols_in.extend(dm_cols)
    cols_out = ["destination", "process", "out"]
    cols_out.extend(dm_cols)
    cols = ["region", "process", "commodity"]
    cols.extend(dm_cols)
    trade_processes = pd.concat(
        [
            model.trade.loc[:, cols_in].rename(
                columns={"origin": "region", "in": "commodity"}
            ),
            model.trade.loc[:, cols_out].rename(
                columns={"destination": "region", "out": "commodity"}
            ),
        ],
        ignore_index=True,
        sort=False,
    )

    # Determine undeclared trade process
    undeclared_td = trade_processes.merge(
        model.processes.loc[:, ["region", "process"]], how="left", indicator=True
    )
    # Keep only those undeclared processes that are in internal regions
    undeclared_td = undeclared_td.loc[
        (
            undeclared_td["region"].isin(model.internal_regions)
            & (undeclared_td["_merge"] == "left_only")
        ),
        cols,
    ]
    # Include additional info from model.commodities
    undeclared_td = undeclared_td.merge(
        model.commodities.loc[:, ["region", "commodity", "csets", "ctslvl", "unit"]],
        how="left",
    )
    # Remove unnecessary columns
    undeclared_td = undeclared_td.drop(columns=["commodity"])
    # Rename to match columns in model.processes
    undeclared_td = undeclared_td.rename(
        columns={"csets": "primarycg", "ctslvl": "tslvl", "unit": "tact"}
    )
    # Specify expected set
    undeclared_td["sets"] = "IRE"
    # Remove full duplicates in case generated
    undeclared_td = undeclared_td.drop_duplicates(keep="last")
    # TODO: Handle possible confilicting input
    # Print warnings in case of conflicting input data
    for i in ["primarycg", "tslvl", "tact"]:
        duplicates = undeclared_td.loc[:, ["region", "process", i]].duplicated(
            keep=False
        )
        if any(duplicates):
            duplicates = undeclared_td.loc[duplicates, ["region", "process", i]]
            processes = duplicates["process"].unique()
            regions = duplicates["region"].unique()
            logger.warning(f"Multiple possible {i} for {processes} in {regions}")

    model.processes = pd.concat([model.processes, undeclared_td], ignore_index=True)

    return tables


def _split_report_options(df: DataFrame) -> DataFrame:
    """RPT_OPT's two indexes are given in one Other_Indexes cell, "NCAP~1" (SysSettings' run-file switches): the
    item, then the option (TIMES-OS reports Cost_NPV only with them)."""
    if not {"attribute", "other_indexes"}.issubset(df.columns):
        return df
    i = (df["attribute"] == "RPT_OPT") & df["other_indexes"].astype(str).str.contains("~", regex=False)
    if i.any():
        parts = df.loc[i, "other_indexes"].astype(str).str.split("~", n=1, expand=True)
        df = df.copy()
        df["stage"] = df["stage"] if "stage" in df.columns else pd.NA
        df["stage"] = df["stage"].astype(object)
        df.loc[i, "other_indexes"] = parts[0].str.strip().str.upper()
        df.loc[i, "stage"] = parts[1].str.strip()
    return df


def _ceff_on_default_groups(df: DataFrame) -> DataFrame:
    """CEFF~MATI is the efficiency of the process's default group (ICMFINPRO01_MATI, named later), not of the row's
    commodity; another Other_Indexes (a user group such as CG_ETHA of the blending processes) leaves the
    commodity's CEFF alone, as in Veda."""
    if "other_indexes" not in df.columns:
        return df
    ceff = df["original_attr"].astype(str).str.upper().isin({"CEFF", "CEFF-I", "CEFF-O", "CEFFICIENCY"})
    i = ceff & df["other_indexes"].isin(default_pcg_suffixes)
    if i.any():
        if "cg" not in df.columns:
            df["cg"] = pd.NA
        df.loc[i & df["cg"].isna(), "cg"] = df.loc[i & df["cg"].isna(), "other_indexes"]
    return df


def _assign_cost(df: DataFrame, veda_ire_sets: DataFrame) -> DataFrame:
    """Veda's COST: the IRE_PRICE of an import, export or mining process (other_indexes IMP or EXP), else the
    process's ACT_COST."""
    cost_mapping = {"MIN": "IMP", "EXP": "EXP", "IMP": "IMP"}
    cost_index = (df["original_attr"] == "COST") & df["process"].notna()

    if any(cost_index):
        processes = set(df[cost_index]["process"].unique())
        # Index of IRE processes and their IRE sets specification
        sets_index = veda_ire_sets["process"].isin(processes) & veda_ire_sets[
            "sets"
        ].isin(cost_mapping.keys())

        ire_processes = set(veda_ire_sets["process"][sets_index])
        other_processes = processes.difference(ire_processes)

        if other_processes:
            # COST of a process that is not an import, export or mining is its ACT_COST, as in Veda
            # (SubRES_22's H2TOBRF)
            index = cost_index & df["process"].isin(other_processes)
            df.loc[index, ["attribute", "original_attr"]] = "ACT_COST"
            cost_index = cost_index & ~index

        if any(ire_processes):
            # Ensure only one IRE set is specified per process
            subst_df = veda_ire_sets[sets_index].drop_duplicates(
                subset="process", keep="last"
            )
            index = cost_index & df["process"].isin(ire_processes)
            df.loc[index, "other_indexes"] = df.loc[index, "process"].replace(
                subst_df.set_index("process")["sets"].replace(cost_mapping).to_dict()
            )
    return df


def _end_of_life_zeros(df: DataFrame, stock: DataFrame) -> DataFrame:
    """A stock given once (STOCK of one year, by region and process) gets a zero at that year plus the process's
    lifetime, as Veda writes it; only where a lifetime is given: without one, Veda writes no end-of-life zero and TIMES
    keeps the stock (the tertiary fuel techs COM*00 and RSDHET00 had their stock end in 2040 with a default life of 30,
    the regenerated NetZero 0.5 % costlier, its salvage value 6 % lower)."""
    life_rp = (
        df[df["original_attr"].isin({"NCAP_TLIFE", "LIFE"})]
        .drop_duplicates(subset=["region", "process"], keep="last")
        .set_index(["region", "process"])["value"]
    )
    rows = stock.merge(life_rp, how="inner", left_index=True, right_index=True)
    rows = rows[pd.to_numeric(rows["value"], errors="coerce").notna()]
    rows["value"] = rows["value"].astype(float).round().astype(int)
    # a lifetime of 1 year: a zero would not matter
    rows = rows[rows["value"] != 1]
    rows["year"] = rows["year"] + rows["value"]
    rows["value"] = 0
    return rows.reset_index()


def _base_zero_flows(df: DataFrame) -> pd.Series:
    """The base-year templates' INPUT/OUTPUT records of 0 that Veda does not write: a 0 is no flow, unless it
    overrides another value of the same flow in its region (a region's 0 over the all-region default), whatever the
    year of that value. With a base year after the templates' year column (2019 for the "2010" column of IND's
    IIS: the default 0.9 of IISSINTER00's coke-oven gas in 2010, Romania's 0 in 2019), matching on the year as well
    dropped the region's 0 and left the default: Romania's sinter burnt coke-oven gas the country does not make."""
    io = df["original_attr"].astype(str).str.upper().isin({"INPUT", "OUTPUT"}) & (df["module_type"] == "base")
    value = pd.to_numeric(df["value"], errors="coerce")
    key = [df[c].astype(str) for c in ["region", "process", "cg"] if c in df.columns]
    others = (io & (value != 0)).groupby(key).transform("any")
    return io & (value == 0) & ~others


def apply_final_fixup(
    config: Config,
    tables: dict[str, DataFrame],
    model: TimesModel,
) -> dict[str, DataFrame]:
    """Clean up remaining issues. Includes handling of aliases that could not be generalised."""
    veda_ire_sets = model.custom_psets
    reg_com_flows = model.topology[["region", "process", "commodity"]].drop_duplicates(
        ignore_index=True
    )
    df = tables[Tag.fi_t]
    df = _split_report_options(df)
    for col in ["other_indexes", "cg"]:
        _populate_defaults(Tag.fi_t, df, col, config, "original_attr")
    _populate_calculated_defaults(df, model)

    df = df[~_base_zero_flows(df)]
    # Veda's END (last year of new capacity) is PRC_NOFF from the year after to EOH
    i = df["original_attr"].astype(str).str.upper() == "END"
    if i.any():
        df.loc[i, "year"] = pd.to_numeric(df.loc[i, "value"], errors="coerce") + 1
        df.loc[i, "year2"] = 9999
        df = df[~(i & df["year"].isna())]
    # Sets given as attributes: a zero value turns the record off
    off = df["attribute"].isin(ATTRIBUTE_SETS) & (pd.to_numeric(df["value"], errors="coerce") == 0)
    df = df[~off]
    # A year range "BOH-EOH" (kept as 0-9999 so far) is written with TIMES's labels BOH and EOH
    ranged = df["year2"].notna()
    if ranged.any():
        df["year"] = df["year"].astype(object)
        df["year2"] = df["year2"].astype(object)
        df.loc[ranged & (pd.to_numeric(df["year"], errors="coerce") == 0), "year"] = "BOH"
        df.loc[pd.to_numeric(df["year2"], errors="coerce") == 9999, "year2"] = "EOH"

    # Veda's cumulative bounds with no first year given (here the default start year) run from BOH to EOH
    i = (
        df["original_attr"].astype(str).str.upper().isin({"CUM", "ACT_CUM", "FLO_CUM"})
        & (df["year2"] == "EOH")
        & (pd.to_numeric(df["year"], errors="coerce") == model.start_year)
    )
    if i.any():
        df["year"] = df["year"].astype(object)
        df.loc[i, "year"] = "BOH"

    df = _assign_cost(df, veda_ire_sets)

    # Use Commodity to store the active commodity for EXP / IMP
    index = df["original_attr"].isin({"COST", "IRE_PRICE"})
    if any(index):
        i_exp = index & (df["other_indexes"] == "EXP")
        df.loc[i_exp, "commodity"] = df.loc[i_exp, "commodity-in"]
        i_imp = index & (df["other_indexes"] == "IMP")
        df.loc[i_imp, "commodity"] = df.loc[i_imp, "commodity-out"]

    # Fill Commodity for COST (alias of IRE_PRICE) if missing
    i_com_na = (df["original_attr"] == "COST") & df["commodity"].isna()
    if any(i_com_na):
        comm_rp = reg_com_flows.groupby(["region", "process"]).agg(set)
        comm_rp["commodity"] = comm_rp["commodity"].str.join(",")
        df = df.set_index(["region", "process"])
        i_cost = df["original_attr"] == "COST"
        df.loc[i_cost, "commodity"] = df["commodity"][i_cost].fillna(
            comm_rp["commodity"].to_dict()
        )
        df = df.reset_index()

    # Handle PRC_RESID specified for a single year
    stock_index = (df["attribute"] == "PRC_RESID") & df["process"].notna()
    if any(stock_index):
        # Include only processes defined in BASE, but not in _SUP or _UPS
        i_vt = (
            stock_index
            & (df["module_name"] == "BASE")
            & (~df["source_filename"].str.contains("_SUP", case=False))
            & (~df["source_filename"].str.contains("_UPS", case=False))
        )
        # Create (region, process) index for data defined in vt
        i_rp_vt = df[i_vt].set_index(["region", "process"]).index.drop_duplicates()
        # Create (region, process) index for which NCAP_BND is specified
        i_rp_ncap_bnd = (
            df[(df["attribute"] == "NCAP_BND") & df["process"].notna()]
            .set_index(["region", "process"])
            .index.drop_duplicates()
        )
        # Exclude processes with NCAP_BND already defined
        i_rp_vt = i_rp_vt.difference(i_rp_ncap_bnd)
        # Create extra rows with NCAP_BND
        ncap_bnd_data = {
            "attribute": "NCAP_BND",
            "limtype": "UP",
            "year": 0,
            "value": 2,
        }
        ncap_bnd_rows = pd.DataFrame(ncap_bnd_data, index=i_rp_vt).reset_index()
        # Create df list to concatenate later on
        df_list = [df, ncap_bnd_rows]
        # Stock indexed by process/region
        cols = ["region", "process", "year"]
        df_rp = (
            df[stock_index]
            .drop_duplicates(subset=cols, keep="last")
            .set_index(["region", "process"])
        )
        # Index of region/process with STOCK specified only once
        i_single_stock = ~df_rp.index.duplicated(keep=False)
        # (Veda also writes the end-of-life zero of a zero stock)
        if any(i_single_stock):
            stock_rows = _end_of_life_zeros(df, df_rp[["attribute", "year"]][i_single_stock])
            if not stock_rows.empty:
                df_list.append(stock_rows)

        df = pd.concat(df_list)
    # Make IRE_FLO out of EFF for IRE processes
    ire_set = set(model.processes["process"][model.processes["sets"] == "IRE"])
    # Calculate index of IRE processes for which EFF is specified
    i_ire_eff = (df["original_attr"] == "EFF") & df["process"].isin(ire_set)
    if any(i_ire_eff):
        df.loc[i_ire_eff, "attribute"] = "IRE_FLO"
        ire_flows = (
            model.trade[["process", "origin", "destination", "in", "out"]]
            .drop_duplicates()
            .rename(columns={"origin": "region"})
        )
        # Keep only those flows that are relevant
        ire_flows = df[["region", "process"]][i_ire_eff].merge(ire_flows, how="inner")
        # Perform an outer merge to include the data for IRE_FLO
        df = df.merge(ire_flows, how="outer")
        # Create the region2 and commodity2 columns if they do not exist
        for col in {"region2", "commodity2"}.difference(df.columns):
            df[col] = pd.NA
        # Recalculate the index of IRE processes for which EFF is specified
        i_ire_eff = (df["original_attr"] == "EFF") & (df["attribute"] == "IRE_FLO")
        # Replace the values in the region2, commodity and commodity2 columns
        for k, v in {
            "destination": "region2",
            "out": "commodity2",
            "in": "commodity",
        }.items():
            df.loc[i_ire_eff, v] = df.loc[i_ire_eff, k]

    # Handle END
    i_end = df["original_attr"] == "END"
    if any(i_end):
        df.loc[i_end, "year"] = df.loc[i_end, "value"].astype("int") + 1

    # Clean up
    # TODO: Do this comprehensively for all relevant tables
    # TODO: Duplicates should only be removed if in the same file/module
    cols_to_keep = {
        "attribute",
        "region",
        "region2",
        "process",
        "commodity",
        "commodity2",
        "other_indexes",
        "cg",
        "year",
        "year2",
        "timeslice",
        "currency",
        "limtype",
        "sow",
        "stage",
        "uc_n",
        "side",
        "module_name",
        "module_type",
        "source_filename",
    }
    keep_cols = cols_to_keep.intersection(df.columns)
    df = df.dropna(subset="value")
    drop_cols = [col for col in df.columns if col != "value" and col not in keep_cols]
    df = df.drop(columns=drop_cols)
    df = df.drop_duplicates(
        subset=list(keep_cols.intersection(df.columns).difference({"source_filename"})),
        keep="last",
    )

    # Control application of i/e rules from syssettings
    if not config.ie_override_in_syssettings:
        df = df.reset_index(drop=True)
        # Remove i/e rules from syssettings if present in BASE and SubRES
        i = (df["year"] == 0) & (
            df["module_type"].isin(["base", "syssettings", "subres"])
        )
        duplicated = df[i].duplicated(
            subset=[
                col
                for col in keep_cols.intersection(df.columns).difference(dm_cols)
                if col != "value"
            ],
            keep=False,
        )
        i = (df["module_type"] == "syssettings") & duplicated
        if any(i):
            df = df[~i]

    # Veda writes no VDA_FLOP of 1 for the primary output: it is the activity itself
    df = df.reset_index(drop=True)
    pcg = model.processes[["region", "process", "primarycg"]].drop_duplicates()
    one = pd.to_numeric(df["value"], errors="coerce") == 1
    flop = df[(df["attribute"] == "VDA_FLOP") & one][["region", "process", "cg"]]
    flop = flop.reset_index().merge(pcg, on=["region", "process"])
    same = flop["cg"].astype(str).str.upper() == flop["primarycg"].astype(str).str.upper()
    df = df.drop(index=flop.loc[same, "index"])

    tables[Tag.fi_t] = df.reset_index(drop=True)

    if Tag.uc_t in tables.keys():
        df = tables[Tag.uc_t]
        keep_cols = cols_to_keep.intersection(df.columns)
        df = df.dropna(subset="value")
        drop_cols = [
            col for col in df.columns if col != "value" and col not in keep_cols
        ]
        df = df.drop(columns=drop_cols)
        df = df.drop_duplicates(
            subset=list(keep_cols.intersection(df.columns)), keep="last"
        )
        tables[Tag.uc_t] = df.reset_index(drop=True)

    return tables


def expand_rows_parallel(
    config: Config,
    tables: list[EmbeddedXlTable],
    model: TimesModel,
) -> list[EmbeddedXlTable]:
    query_columns_lists = [
        (config.query_columns[Tag(table.tag)] if Tag.has_tag(table.tag) else set())
        for table in tables
    ]
    lists_columns_lists = [
        (config.lists_columns[Tag(table.tag)] if Tag.has_tag(table.tag) else set())
        for table in tables
    ]
    with ProcessPoolExecutor(max_workers) as executor:
        return list(
            executor.map(expand_rows, query_columns_lists, lists_columns_lists, tables)
        )
