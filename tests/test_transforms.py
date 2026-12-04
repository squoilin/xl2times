import pandas as pd
import pytest
from pandas import DataFrame

from xl2times import transforms, utils
from xl2times.datatypes import (
    Config,
    EmbeddedXlTable,
    TimesModel,
)
from xl2times.transforms import (
    _count_comm_group_vectorised,
    _match_wildcards,
    _process_comm_groups_vectorised,
    commodity_map,
    process_map,
)

utils.setup_logger(None)

pd.set_option("display.max_rows", 20)
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 300)
pd.set_option("display.max_colwidth", 75)
pd.set_option("display.precision", 3)


@pytest.fixture(scope="module")
def config() -> Config:
    """A fixture to create Config."""
    return Config(
        mapping_file="times_mapping.txt",
        times_info_file="times-info.json",
        times_sets_file="times-sets.json",
        veda_tags_file="veda-tags.json",
        veda_attr_defaults_file="veda-attr-defaults.json",
        regions="",
        include_dummy_imports=False,
        case=None,
    )


class TestTransforms:
    def test_explode_process_commodity_cols(self):
        df = DataFrame(
            {
                "process": ["a", "b", ["c", "d"]],
                "commodity": [["v", "w", "x"], "y", "z"],
            }
        )
        df2 = transforms.explode_process_commodity_cols(
            None,  # pyright: ignore
            {"name": df.copy()},
            None,  # pyright: ignore
        )
        correct = DataFrame(
            {
                "process": ["a", "a", "a", "b", "c", "d"],
                "commodity": ["v", "w", "x", "y", "z", "z"],
            }
        )
        assert df2["name"].equals(correct)

    def test_uc_wildcards(self):
        """Tests logic that matches wildcards in the process_uc_wildcards transform."""
        import pickle

        df_in = pd.read_parquet("tests/data/process_uc_wildcards_ireland_data.parquet")
        with open("tests/data/process_uc_wildcards_ireland_dict.pkl", "rb") as f:
            dictionary = pickle.load(f)
        df = df_in.copy()

        for result_col, item_map in {
            "process": process_map,
            "commodity": commodity_map,
        }.items():
            df = _match_wildcards(df, item_map, dictionary, result_col)

        # unit tests
        assert df is not None and not df.empty
        assert (
            df.shape[0] >= df_in.shape[0]
        ), "should have more rows after processing uc_wildcards"
        assert (
            df.shape[1] < df_in.shape[1]
        ), "should have fewer columns after processing uc_wildcards"
        assert "process" in df.columns, "should have added process column"
        assert "commodity" in df.columns, "should have added commodity column"

    def test_generate_commodity_groups(self):
        """Tests that the _count_comm_group_vectorised function works as expected.

        Full austimes run:
            Vectorised version took 0.021999 seconds
            looped version took 966.653371 seconds
            43958x speedup
        """
        # data extracted immediately before the original for loops
        comm_groups = pd.read_parquet(
            "tests/data/comm_groups_austimes_test_data.parquet"
        ).drop(columns=["commoditygroup"])

        # filter data so test runs faster
        comm_groups = comm_groups.query("region in ['ACT', 'NSW']")

        comm_groups2 = comm_groups.copy()
        _count_comm_group_vectorised(comm_groups2)
        assert comm_groups2.drop(columns=["commoditygroup"]).equals(comm_groups)
        assert comm_groups2.shape == (comm_groups.shape[0], comm_groups.shape[1] + 1)

    def test_default_pcg_vectorised(self):
        """Tests the default primary commodity group identification logic runs
        correctly.

        Full austimes run:
            Looped version took 1107.66 seconds
            Vectorised version took 62.85 seconds
        """
        # data extracted immediately before the original for loops
        comm_groups = pd.read_parquet("tests/data/austimes_pcg_test_data.parquet")

        comm_groups = comm_groups[(comm_groups["region"].isin(["ACT", "NT"]))]
        comm_groups2 = _process_comm_groups_vectorised(
            comm_groups.copy(), transforms.csets_ordered_for_pcg
        )
        assert comm_groups2 is not None and not comm_groups2.empty
        assert comm_groups2.shape == (comm_groups.shape[0], comm_groups.shape[1] + 1)
        assert comm_groups2.drop(columns=["DefaultVedaPCG"]).equals(comm_groups)

    def test_harmonise_tradelinks(self, config):
        """Tests that harmonise_tradelinks runs successfully and produces tables with expected tags and trade processes."""
        model = TimesModel()
        cols = ["COFFEE", "ECU", "EUR", "BRA"]
        data = [
            ["ECU", pd.NA, 1, "1.0"],
            ["EUR", "2", "0.0", "COFFEE-TRD"],
            ["BRA", 0, pd.NA, 0],
        ]
        tables = [
            EmbeddedXlTable(
                tag="~TRADELINKS",
                uc_sets=dict(),
                sheetname="Uni_trades",
                range="",
                filename="",
                dataframe=DataFrame(data=data, columns=cols),
            ),
            EmbeddedXlTable(
                tag="~TRADELINKS",
                uc_sets=dict(),
                sheetname="Bi_trades",
                range="",
                filename="",
                dataframe=DataFrame(data=data, columns=cols),
            ),
            EmbeddedXlTable(
                tag="~TRADELINKS",
                uc_sets=dict(),
                sheetname="trades",
                range="",
                filename="",
                dataframe=DataFrame(data=data, columns=cols),
            ),
        ]

        expected = {
            "Uni_trades": {
                "tag": "~TRADELINKS_DINS",
                "processes": {
                    "TU_COFFEE_ECU_EUR_01",
                    "TU_COFFEE_ECU_BRA_01",
                    "TU_COFFEE_EUR_ECU_01",
                    "COFFEE-TRD",
                },
            },
            "Bi_trades": {
                "tag": "~TRADELINKS_DINS",
                "processes": {
                    "TB_COFFEE_ECU_EUR_01",
                    "TB_COFFEE_ECU_BRA_01",
                    "COFFEE-TRD",
                },
            },
            "trades": {
                "tag": "~TRADELINKS_DINS",
                "processes": {
                    "TB_COFFEE_ECU_EUR_01",
                    "TU_COFFEE_ECU_BRA_01",
                    "COFFEE-TRD",
                },
            },
        }

        transformed_tables = transforms.harmonise_tradelinks(config, tables, model)
        for table in transformed_tables:
            test = table.sheetname
            assert (
                table.tag == expected[test]["tag"]
            ), f"{test} should have expected tag"
            assert (
                set(table.dataframe["process"]) == expected[test]["processes"]
            ), f"{test} should have expected trade processes"


if __name__ == "__main__":
    # TestTransforms().test_default_pcg_vectorised()
    TestTransforms().test_uc_wildcards()


def test_attrib_cond_sees_the_whole_case_per_region_and_module():
    """Attrib_Cond keeps the processes that have (or, "-ATTR", lack) records of the attribute in the row's region.
    The JRC_BAU regeneration was infeasible when only the data tables counted (NO's RCAP_BND of a later scenario
    was missed), and lost 150 PRC_CAPACT values when BY_Trans's "E*" counted for SubRES plants (EUWINONL01)."""
    nan = float("nan")
    processes = DataFrame(
        [("BASE", "base", "P1"), ("BASE", "base", "P2"), ("11_TECHS_POWER", "subres", "W1")],
        columns=["module_name", "module_type", "process"],
    )
    fi_t = DataFrame([("STOCK", "P1", "AT")], columns=["attribute", "process", "region"])
    by_trans = DataFrame(
        [("CAP2ACT", ["P1", "W1"], nan, "BASE", "base", nan)],
        columns=["attribute", "process", "region", "module_name", "module_type", "attrib_cond"],
    )
    scenarios = DataFrame(
        [
            ("RCAP_BND", ["P2"], "AT", "KILL", "scen", nan),
            ("CAP2ACT", ["P2"], nan, "BAU-GENERAL", "scen", "-CAP2ACT"),
        ],
        columns=["attribute", "process", "region", "module_name", "module_type", "attrib_cond"],
    )
    rows = DataFrame(
        [
            ("PRC_CAPACT", ["P1", "P2", "W1"], nan, "-CAP2ACT"),
            ("CAP_BND", ["P1", "P2"], "AT", "RCAP_BND"),
            ("CAP_BND", ["P1", "P2"], "BE", "RCAP_BND"),
            ("NCAP_COST", ["P1", "P2"], "AT", "-PRC_RESID"),
            ("NCAP_COST", ["P1", "P2"], "BE", "-PRC_RESID"),
        ],
        columns=["attribute", "process", "region", "attrib_cond"],
    )
    out = transforms._apply_attrib_cond(rows, fi_t, [by_trans, scenarios], processes)
    # BY_Trans reaches its own module's P1, not the SubRES plant W1; a conditional insert is no record
    assert out.at[0, "process"] == ["P2", "W1"]
    # a later scenario's record counts, in its region only
    assert out.at[1, "process"] == ["P2"]
    assert out.at[2, "process"] == []
    # aliases are TIMES attributes (STOCK is PRC_RESID), per region
    assert out.at[3, "process"] == ["P2"]
    assert out.at[4, "process"] == ["P1", "P2"]


def test_uc_dummies_are_commodity_groups():
    """The UC dummies are added after create_model_cgs: without their own commodity groups COM_GRP missed them
    (50 domain violations in TIMES-OS for the JRC_BAU regeneration; Veda's base.dd lists them in COM_GRP)."""
    from types import SimpleNamespace

    from xl2times.datatypes import Tag

    model = TimesModel(
        internal_regions={"AT", "BE"},
        commodities=DataFrame([("AT", "ELC", "NRG")], columns=["region", "commodity", "csets"]),
        commodity_groups=DataFrame(
            [("AT", "ELC", "ELC", False)], columns=["region", "commodity", "commoditygroup", "gmap"]
        ),
        user_constraints=DataFrame([("UC1", "AT")], columns=["name", "region"]),
        start_year=2005,
    )
    tables = {Tag.uc_t: DataFrame(columns=["uc_n", "attribute", "value"])}
    transforms.add_uc_dummies(SimpleNamespace(include_dummy_imports=True), tables, model)
    cgs = set(zip(model.commodity_groups["region"], model.commodity_groups["commoditygroup"]))
    # declared in every region, each its own group
    assert {("AT", "UC1_"), ("AT", "UC1-"), ("BE", "UC1_"), ("BE", "UC1-"), ("AT", "ELC")} <= cgs
    assert not model.commodity_groups["gmap"].any()


def test_uc_topology_knows_commodity_based_emissions(config):
    """A fuel's consumers emit its VDA_EMCB emissions: the ESR target's -1 x TRA_Bunk TRACO2N term was dropped as
    off-topology, the bunkers counted against the national cap and the JRC_BAU regeneration was infeasible."""
    from xl2times.datatypes import Tag

    nan = float("nan")
    model = TimesModel(
        internal_regions={"AT"},
        processes=DataFrame([("AT", "TRA_Bunk")], columns=["region", "process"]),
        commodities=DataFrame([("AT", "TRADST"), ("AT", "TRACO2N")], columns=["region", "commodity"]),
        topology=DataFrame([("AT", "TRA_Bunk", "TRADST", "IN")], columns=["region", "process", "commodity", "io"]),
        implied_topology=DataFrame(columns=["region", "process", "commodity", "io"]),
        trade=DataFrame(columns=["origin", "destination", "process", "in", "out"]),
    )
    tables = {
        Tag.fi_t: DataFrame(
            [("VDA_EMCB", nan, "TRADST", "TRACO2N", 0.074)],
            columns=["attribute", "region", "commodity", "other_indexes", "value"],
        ),
        Tag.uc_t: DataFrame(
            [("UC_FLO", "UCS_ESR", "AT", "TRA_Bunk", "TRACO2N", "A", -1.0)],
            columns=["attribute", "uc_n", "region", "process", "commodity", "top_check", "value"],
        ),
    }
    out = transforms.verify_uc_topology(config, tables, model)[Tag.uc_t]
    assert list(zip(out["process"], out["commodity"])) == [("TRA_Bunk", "TRACO2N")]


def test_attrib_cond_ignores_the_rows_own_workbook():
    """SubRes_00_Nuc-EU_Trans sets NCAP_COST 2010 with "-NCAP_COST" beside unconditional NCAP_COST rows of
    2020-2050: counting those, 189 nuclear units lost their 2010 investment, fixed and variable costs."""
    nan = float("nan")
    cols = ["attribute", "process", "region", "module_name", "module_type", "source_filename", "attrib_cond"]
    nuc_trans = DataFrame(
        [("NCAP_COST", ["ENFR_X", "ENFR_Y"], nan, "00_NUC-EU", "subres", "SubRes_00_Nuc-EU_Trans", nan)],
        columns=cols,
    )
    other = DataFrame([("INVCOST", ["ENFR_Y"], nan, "BAU-GENERAL", "scen", "Scen_Other", nan)], columns=cols)
    processes = DataFrame(
        [("00_NUC-EU", "subres", "ENFR_X"), ("00_NUC-EU", "subres", "ENFR_Y")],
        columns=["module_name", "module_type", "process"],
    )
    rows = DataFrame(
        [("NCAP_COST", ["ENFR_X", "ENFR_Y"], nan, "SubRes_00_Nuc-EU_Trans", "-NCAP_COST")],
        columns=["attribute", "process", "region", "source_filename", "attrib_cond"],
    )
    fi_t = DataFrame(columns=["attribute", "process", "region"])
    out = transforms._apply_attrib_cond(rows, fi_t, [nuc_trans, other], processes)
    # its own workbook's 2020-2050 costs do not count; another workbook's INVCOST (NCAP_COST) does
    assert out.at[0, "process"] == ["ENFR_X"]
    # a condition on another attribute sees the own workbook: Power_from_JRC-IDEES-2015's RCAP_BND rows follow
    # its own CAP_BND (NO's gas CHPs: retired from 2005, not 2020, else the model is infeasible)
    retire = DataFrame(
        [("CAP_BND", ["ECHP_GAS"], "NO", "SC", "scen", "Scen_Power", nan)], columns=cols
    )
    rows = DataFrame(
        [("RCAP_BND", ["ECHP_GAS"], "NO", "Scen_Power", "CAP_BND"),
         ("RCAP_BND", ["ECHP_GAS"], "NO", "Scen_Power", "-CAP_BND")],
        columns=["attribute", "process", "region", "source_filename", "attrib_cond"],
    )
    out = transforms._apply_attrib_cond(rows, fi_t, [retire], processes)
    assert out.at[0, "process"] == ["ECHP_GAS"] and out.at[1, "process"] == []


def test_value_condition_on_commodities_keeps_them_all():
    """REN_Accounting's COM_TAXNET with COM_PROJ >0.001 reaches every demand of its Cset in Veda, also those
    projected at 0 (129 taxes of MT, IE, DK... were missing when the condition filtered the commodities)."""
    fi_t = DataFrame(
        [("COM_PROJ", "MT", nan := float("nan"), "TRAI_FRT", 0.0), ("COM_PROJ", "MT", nan, "TRAI_PAS", 5.0)],
        columns=["attribute", "region", "process", "commodity", "value"],
    )
    df = DataFrame(
        [("COM_TAXNET", "MT", float("nan"), ["TRAI_FRT", "TRAI_PAS"], "COM_PROJ", ">0.001")],
        columns=["attribute", "region", "process", "commodity", "attrib_cond", "val_cond"],
    )
    transforms._filter_by_attribute_values(df, 0, fi_t)
    assert df.at[0, "commodity"] == ["TRAI_FRT", "TRAI_PAS"]
    # on processes the condition still selects
    procs = DataFrame(
        [("NCAP_AF", "MT", ["P1", "P2"], "NCAP_PASTI", ">0.5")],
        columns=["attribute", "region", "process", "attrib_cond", "val_cond"],
    )
    pasti = DataFrame([("NCAP_PASTI", "MT", "P1", 1.0), ("NCAP_PASTI", "MT", "P2", 0.1)],
                      columns=["attribute", "region", "process", "value"])
    transforms._filter_by_attribute_values(procs, 0, pasti)
    assert procs.at[0, "process"] == ["P1"]


def test_cost_is_act_cost_outside_trade_processes():
    """Veda's COST is IRE_PRICE for imports, exports and mining, else ACT_COST: SubRES_22's H2TOBRF (a PRE
    process) lost its ACT_COST of 1.2 in all 31 regions when COST was always IRE_PRICE."""
    df = DataFrame(
        [
            ("IRE_PRICE", "COST", "IMPBRFCA3", float("nan"), 0.015),
            ("IRE_PRICE", "COST", "H2TOBRF", float("nan"), 1.2),
        ],
        columns=["attribute", "original_attr", "process", "other_indexes", "value"],
    )
    ire_sets = DataFrame([("IMPBRFCA3", "IMP")], columns=["process", "sets"])
    out = transforms._assign_cost(df, ire_sets).set_index("process")
    assert out.at["IMPBRFCA3", "attribute"] == "IRE_PRICE" and out.at["IMPBRFCA3", "other_indexes"] == "IMP"
    assert out.at["H2TOBRF", "attribute"] == "ACT_COST"


def test_ceff_on_a_default_group():
    """CEFF~MATI is the efficiency of the process's material inputs (group ICMFINPRO01_MATI), not of its
    output: on ICM it left the cement finishing process unused and the cement demand to the dummy imports
    (5.3 M of the regenerated BAU's objective). A user group in Other_Indexes (CG_ETHA of the blending
    processes) does not move the CEFF off its commodity."""
    df = DataFrame(
        [("ACT_EFF", "CEFF", "ICMFINPRO01", "MATI", pd.NA, 1.0),
         ("ACT_EFF", "CEFF", "BLDGSLE85", "CG_ETHA", "BIOETHA", 0.0268)],
        columns=["attribute", "original_attr", "process", "other_indexes", "commodity", "value"],
    )
    out = transforms._ceff_on_default_groups(df)
    assert out.at[0, "cg"] == "MATI" and pd.isna(out.at[1, "cg"])


def test_wildcards_see_emission_outputs_as_veda():
    """Pset_CO *SCO2N (ZIETASSUMPTIONS' START 2030, the DRATE 0.12 of CCS) must match the CCS plants that
    Scen_EmisCO2 gives an ELCSCO2N factor by pattern ("EU*,PU*,CO*" with "*CCS*" in the description), and not an
    industrial CHP whose INDSCO2N factor is 0: both were wrong and made CCS earlier and cheaper (BAU 15 % low)."""
    from xl2times.datatypes import Tag

    nan = float("nan")
    model = TimesModel(
        processes=DataFrame(
            [("EUCCGASCCSPOS20", "Gas CCS post-combustion", "ELE"), ("CHPINDCSGAS15", "CHP CO2Seq GAS", "CHP"),
             ("EUCCGAS20", "Gas CC", "ELE")],
            columns=["process", "description", "sets"],
        ),
        commodities=DataFrame(
            [("ELCGAS", "NRG", "gas"), ("ELCSCO2N", "ENV", "captured"), ("INDSCO2N", "ENV", "captured")],
            columns=["commodity", "csets", "description"],
        ),
        topology=DataFrame(
            [("EUCCGASCCSPOS20", "ELCGAS", "IN"), ("EUCCGAS20", "ELCGAS", "IN"), ("CHPINDCSGAS15", "ELCGAS", "IN")],
            columns=["process", "commodity", "io"],
        ),
        custom_psets=DataFrame(columns=["process", "sets"]),
        user_psets=DataFrame(columns=["process", "sets"]),
        user_csets=DataFrame(columns=["commodity", "csets"]),
    )
    tables = {
        Tag.fi_t: DataFrame([("ENV_ACT", "CHPINDCSGAS15", "INDSCO2N", 0.0)],
                            columns=["attribute", "process", "commodity", "value"]),
        Tag.tfm_ins: DataFrame(
            [("FLO_EMIS", "ELCGAS", "EU*,PU*,CO*", "*seq*,*CCS*", "ELCSCO2N", 48.2)],
            columns=["attribute", "pset_ci", "pset_pn", "pset_pd", "cset_cn", "value"],
        ),
    }
    dictionary = transforms.generate_topology_dictionary(tables, model)
    row = pd.Series({"pset_co": "*SCO2N"})
    assert sorted(transforms.get_matching_items(row, dictionary, process_map)) == ["EUCCGASCCSPOS20"]



def test_wildcards_see_trade_link_flows():
    """Pset_CI ELCNUC* matches the nuclear export links (TU_ELCNUC_FR_BE_01 takes ELCNUC in France), as in Veda:
    NetZero's UCE_LimitAll_EE32_5 lost their 28 UC_ACT terms when the links had no flows for the wildcards."""
    model = TimesModel(
        processes=DataFrame([("TU_ELCNUC_FR_BE_01", "link", "IRE"), ("ENFR_X", "plant", "ELE")],
                            columns=["process", "description", "sets"]),
        commodities=DataFrame([("ELCNUC", "NRG", "nuclear electricity")], columns=["commodity", "csets", "description"]),
        topology=DataFrame([("ENFR_X", "ELCNUC", "OUT")], columns=["process", "commodity", "io"]),
        trade=DataFrame([("FR", "ELCNUC", "BE", "ELCNUC", "TU_ELCNUC_FR_BE_01")],
                        columns=["origin", "in", "destination", "out", "process"]),
        custom_psets=DataFrame(columns=["process", "sets"]),
        user_psets=DataFrame(columns=["process", "sets"]),
        user_csets=DataFrame(columns=["commodity", "csets"]),
    )
    dictionary = transforms.generate_topology_dictionary({}, model)
    row = pd.Series({"pset_ci": "ELCNUC*"})
    assert transforms.get_matching_items(row, dictionary, process_map) == ["TU_ELCNUC_FR_BE_01"]


def test_ceff_update_leaves_eff_records():
    """Scen_UC_RSD-COM's COP_HP updates the CEFF of "R_ES-SH*ELC*" ground heat pumps by regional factors; Veda
    leaves the base-year heat pumps' EFF (an activity efficiency of 3) alone, as an EFF update leaves CEFF ones."""
    from xl2times.datatypes import Tag

    nan = float("nan")
    cols = ["process", "commodity", "attribute", "original_attr", "region", "year", "limtype", "value",
            "module_name", "timeslice"]
    table = DataFrame(
        [("R_ES-SH-DH_ELC-HPG", "R_ES-DH-SPHEAT", "ACT_EFF", "EFF", "AT", 2010, nan, 3.0, "BASE", "ANNUAL"),
         ("R_ES-SH-DH_ELC06", "R_ES-DH-SPHEAT", "ACT_EFF", "CEFF", "AT", 2011, nan, 3.6, "30_TECHS", "ANNUAL")],
        columns=cols,
    )
    row = pd.Series({
        "process": ["R_ES-SH-DH_ELC-HPG", "R_ES-SH-DH_ELC06"], "commodity": ["R_ES-DH-SPHEAT"],
        "attribute": "ACT_EFF", "original_attr": "CEFF", "region": "AT", "year": nan, "limtype": nan,
        "timeslice": nan, "value": "*1.005", "module_type": "scen", "module_name": "UC_RSD-COM", "sourcescen": nan,
        "source_filename": "Scen_UC_RSD-COM", "submodule": "main",
    })
    out = transforms._process_query((0, row), table, Tag.tfm_upd)
    assert list(out["process"]) == ["R_ES-SH-DH_ELC06"]


def test_zero_emission_rows_are_no_flow():
    """CHPINDCSGAS15's rows of INDSCO2N, INDSO2N... with ENV_ACT 0 in every year: Veda writes no flow (and no
    factor), so the CHP is not a *SCO2N producer (ZIETASSUMPTIONS' START 2030 is for the CCS plants); a row with
    one non-zero factor stays."""
    df = DataFrame(
        [("CHPINDCSGAS15", "INDSCO2N", "ENV_ACT", 2015, 0.0), ("CHPINDCSGAS15", "INDSCO2N", "ENV_ACT", 2025, 0.0),
         ("CHPINDCSGAS15", "INDCOXN", "ENV_ACT", 2015, 0.0062), ("CHPINDCSGAS15", "INDCOXN", "ENV_ACT", 2006, 0.0),
         ("CHPINDCSGAS15", "INDELC", "EFF", 2015, 0.47)],
        columns=["process", "commodity-out", "attribute", "year", "value"],
    )
    assert list(transforms._zero_emission_flows(df)) == [True, True, False, False, False]


def test_report_options_split():
    """SysSettings' RPT_OPT rows give "NCAP~1" in Other_Indexes: the item and the option. Unsplit, the 11 switches
    were lost and the regenerated runs reported no Cost_NPV."""
    df = DataFrame([("RPT_OPT", "NCAP~1", 1.0), ("RPT_OPT", "ACT~9", 0.001), ("ACT_EFF", "ACT", 1.0)],
                   columns=["attribute", "other_indexes", "value"])
    out = transforms._split_report_options(df)
    assert list(out["other_indexes"]) == ["NCAP", "ACT", "ACT"]
    assert list(out["stage"][:2]) == ["1", "9"] and pd.isna(out.at[2, "stage"])


def test_base_year_conditions_see_no_scenario():
    """BY_Trans gives CUM 0 to the reserves without a COST ("-COST"); Norway's MINOILRSV2 has none in the base year
    (only Scen_FuelPrices_REF2016 prices it), so it gets CUM 0 as published; a scenario's condition does see the
    scenario's COST. Without it, the regenerated BAU drew on an empty reserve."""
    nan = float("nan")
    fi_t = DataFrame([("COST", "MINOILRSV2", "LT", "base")], columns=["attribute", "process", "region", "module_type"])
    prices = DataFrame(
        [("COST", ["MINOILRSV2"], "NO", "FUELPRICES_REF2016", "scen", "Scen_FuelPrices_REF2016", nan)],
        columns=["attribute", "process", "region", "module_name", "module_type", "source_filename", "attrib_cond"],
    )
    rows = DataFrame(
        [("ACT_CUM", ["MINOILRSV2"], "NO", "base", "BY_Trans", "-COST"),
         ("ACT_CUM", ["MINOILRSV2"], "NO", "scen", "Scen_Other", "-COST")],
        columns=["attribute", "process", "region", "module_type", "source_filename", "attrib_cond"],
    )
    out = transforms._apply_attrib_cond(rows, fi_t, [prices])
    assert out.at[0, "process"] == ["MINOILRSV2"] and out.at[1, "process"] == []


def test_trade_links_matched_on_their_side():
    """A row selecting processes by their input (ZIETASSUMPTIONS' START of the ELCNUC* consumers, NetZero's
    UCE_LimitAll_EE32_5) reaches the nuclear export link in France, where it takes ELCNUC, not in Belgium."""
    rows = DataFrame([("START", "ELCNUC*", float("nan"), ["TU_ELCNUC_FR_BE_01", "ENBE_X"])],
                     columns=["attribute", "pset_ci", "pset_co", "process"])
    rows = transforms._mark_trade_side(rows)
    assert rows.at[0, "trade_side"] == "IN"
    # exclusions only select every process, the exports among them (UCE_LimitAll_EE32_5's EXPBIO*): no side
    excl = DataFrame([("UC_ACT", float("nan"), "-BIOEMHV,-BIOETHA")], columns=["attribute", "pset_ci", "pset_co"])
    assert "trade_side" not in transforms._mark_trade_side(excl).columns
    by_region = DataFrame(
        [("FR", "TU_ELCNUC_FR_BE_01", "IN"), ("BE", "TU_ELCNUC_FR_BE_01", "IN"), ("BE", "ENBE_X", "IN")],
        columns=["region", "process", "trade_side"],
    )
    trade = DataFrame([("FR", "ELCNUC", "BE", "ELCNUC", "TU_ELCNUC_FR_BE_01")],
                      columns=["origin", "in", "destination", "out", "process"])
    out = transforms._keep_trade_side(by_region, trade)
    assert list(zip(out["region"], out["process"])) == [("FR", "TU_ELCNUC_FR_BE_01"), ("BE", "ENBE_X")]
    assert "trade_side" not in out.columns
    # a fresh index (apply_transform_tables aligns its masks with a merged table: gaps kept invalid rows)
    assert list(out.index) == [0, 1]


def test_zero_inputs_are_no_flow():
    """An INPUT (OUTPUT) of 0 creates no input (output) flow in its region (Veda): NEUDEMAND00's OILRFG where 0,
    SubRES_10's INDCOK of ICMDRYPRD01, whose row keeps its AF and costs; navigation's TRAGSLSP95 input of 0 leaves its
    TNav output; a 0 in one region of a row with a value for all regions keeps the flow and the 0 (SPIPGAS100's
    SUPRPP in FI). The regenerated BAU had these fuels as inputs, with the ETS emission factors that TFM_INS inserts
    on them."""
    nan = float("nan")
    df = DataFrame(
        [("NEUDEMAND00", "OILRFG", None, "INPUT", "AT", 0.0), ("NEUDEMAND00", "OILRFG", None, "INPUT", "DE", 0.0016),
         ("ICMDRYPRD01", "INDCOK", None, "AF", nan, 0.95), ("ICMDRYPRD01", "INDCOK", None, "INPUT", nan, 0.0),
         ("ICMDRYPRD01", "INDGAS", None, "INPUT", nan, 0.0058),
         ("SPIPGAS100", "SUPRPP", None, "INPUT", nan, 1.3e-6), ("SPIPGAS100", "SUPRPP", None, "INPUT", "FI", 0.0),
         ("TRA_NAV", "TRAGSLSP95", "TNAV", "INPUT", "AT", 0.0)],
        columns=["process", "commodity-in", "commodity-out", "attribute", "region", "value"],
    )
    zero = transforms._zero_flow_rows(df)
    assert list(zero["in"]) == [True, False, True, True, False, False, True, True]
    assert not zero["out"].any()
    side = pd.Series([("in" if z and a == "INPUT" else None) for z, a in zip(zero["in"], df["attribute"])])
    topology = DataFrame(
        [("DE", "NEUDEMAND00", "OILRFG"), ("FI", "SPIPGAS100", "SUPRPP"), ("AT", "ICMDRYPRD01", "INDGAS"),
         ("AT", "TRA_NAV", "TNAV")],
        columns=["region", "process", "commodity"],
    )
    out = transforms._drop_zero_flow_data(df.assign(_zero_flow=side), topology)
    assert list(out["attribute"]) == ["INPUT", "AF", "INPUT", "INPUT", "INPUT"]
    assert list(out["region"].fillna("-")) == ["DE", "-", "-", "-", "FI"] and "_zero_flow" not in out.columns


def test_unavailable_module_drops_its_own_flows(config):
    """ICLSTDPRO01 is a base-year process and also a SubRES_10 one (ICLHTH -> SYNH2CT) that the SubRES's TFM_AVA
    makes unavailable everywhere: the base-year flows stay, the SubRES ones go (they did not, without data)."""
    model = TimesModel()
    model.processes = DataFrame(
        [("AT", "ICLSTDPRO01", "BASE"), ("AT", "ICLSTDPRO01", "SUBRES_10")],
        columns=["region", "process", "module_name"],
    )
    model.topology = DataFrame(
        [("AT", "ICLSTDPRO01", "INDELC", "IN", "BASE"), ("AT", "ICLSTDPRO01", "ICLHTH", "IN", "SUBRES_10"),
         ("AT", "ICLSTDPRO01", "SYNH2CT", "OUT", "SUBRES_10")],
        columns=["region", "process", "commodity", "io", "module_name"],
    )
    tables = {
        transforms.Tag.tfm_ava: DataFrame([(["ICLSTDPRO01"], "AT", "SUBRES_10", 0)],
                                          columns=["process", "region", "module_name", "value"]),
        transforms.Tag.fi_t: DataFrame([("AT", "ICLSTDPRO01", "SUBRES_10", "NCAP_COST", 750.0)],
                                       columns=["region", "process", "module_name", "attribute", "value"]),
    }
    transforms.enforce_availability(config, tables, model)
    assert list(model.topology["commodity"]) == ["INDELC"]
    assert tables[transforms.Tag.fi_t].empty


def test_worker_count_follows_the_allocation(monkeypatch):
    """Pools are sized by the CPUs the process may use (a Slurm allocation), capped, not by the node's CPU count:
    on nic6 (384 CPUs per node) a 56-core job started 192 workers, each with a copy of the data table, and ran out
    of its 106 GB."""
    monkeypatch.delenv("XL2TIMES_WORKERS", raising=False)
    monkeypatch.setattr(utils.os, "sched_getaffinity", lambda pid: set(range(56)), raising=False)
    monkeypatch.setattr(utils.os, "cpu_count", lambda: 384)
    assert utils.available_cpus() == 56 and utils.worker_count() == 8
    monkeypatch.setattr(utils.os, "sched_getaffinity", lambda pid: {0, 1, 2}, raising=False)
    assert utils.worker_count() == 3
    monkeypatch.setenv("XL2TIMES_WORKERS", "2")
    assert utils.worker_count() == 2


def test_milestone_year_periods():
    """ActivePDef naming a ~Milestoneyears list (the 2019 base year's milestones 2019, 2020, 2023, 2025, 2030 ... 2060,
    decision D10 of the update): the milestones as given, TIMES's boundaries halfway between them (ALTOBJ). Period
    lengths alone cannot give 2023 and 2025 as consecutive midpoints."""
    df = transforms._milestone_periods(2019, [2019, 2020, 2023, 2025, 2030, 2035, 2040, 2045, 2050, 2060])
    assert list(df["m"]) == [2019, 2020, 2023, 2025, 2030, 2035, 2040, 2045, 2050, 2060]
    assert list(df["b"]) == [2019, 2020, 2022, 2025, 2028, 2033, 2038, 2043, 2048, 2056]
    assert list(df["e"]) == [2019, 2021, 2024, 2027, 2032, 2037, 2042, 2047, 2055, 2065]
    assert (df["d"] == df["e"] - df["b"] + 1).all()


def test_inputs_matched_in_the_region():
    """A row selecting processes by their inputs (Pset_CI IND*, ZIETASSUMPTIONS_DRATE's 0.12) keeps a process only in
    the regions where it has such an input: ICMFINPRO00 takes INDELC in AT, not in LT (the regenerated NetZero had
    33 discount rates and 1,300 emission factors the published model has not); trade links are left to the
    trade-side rule."""
    df = DataFrame(
        [("NCAP_DRATE", "AT", "ICMFINPRO00", 0.12, "IND*"), ("NCAP_DRATE", "LT", "ICMFINPRO00", 0.12, "IND*"),
         ("NCAP_DRATE", "LT", "TB_X_LT_AT", 0.12, "IND*"), ("NCAP_DRATE", "LT", "ICMFINPRO00", 0.1, None)],
        columns=["attribute", "region", "process", "value", "pset_ci_regional"],
    )
    topology = DataFrame(
        [("AT", "ICMFINPRO00", "INDELC", "IN"), ("AT", "ICMFINPRO00", "MCMCLK", "IN"), ("LT", "ICMFINPRO00", "MCMCLK", "IN")],
        columns=["region", "process", "commodity", "io"],
    )
    trade = DataFrame([("TB_X_LT_AT", "LT", "AT")], columns=["process", "origin", "destination"])
    out = transforms._keep_regional_inputs(df, topology, trade)
    assert list(zip(out["region"], out["process"], out["value"])) == [
        ("AT", "ICMFINPRO00", 0.12), ("LT", "TB_X_LT_AT", 0.12), ("LT", "ICMFINPRO00", 0.1)]
    assert "pset_ci_regional" not in out.columns


def test_end_of_life_zero_only_with_a_lifetime():
    """A single stock gets its end-of-life zero at stock year + lifetime only where a lifetime is given (Veda): the
    tertiary fuel techs COM*00, without one, kept their stock in the published model; with a default life of 30 the
    regenerated NetZero lost it in 2040 and came out 0.5 % costlier."""
    df = DataFrame(
        [("AT", "INFSTMGAS00", "NCAP_TLIFE", 30), ("AT", "TRA_MOT_GAS", "LIFE", 12)],
        columns=["region", "process", "original_attr", "value"],
    )
    stock = DataFrame(
        [("AT", "INFSTMGAS00", "PRC_RESID", 2010), ("AT", "TRA_MOT_GAS", "PRC_RESID", 2010),
         ("AT", "COMBIO00", "PRC_RESID", 2010)],
        columns=["region", "process", "attribute", "year"],
    ).set_index(["region", "process"])
    out = transforms._end_of_life_zeros(df, stock)
    assert sorted(zip(out["process"], out["year"], out["value"])) == [("INFSTMGAS00", 2040, 0), ("TRA_MOT_GAS", 2022, 0)]


def test_region_zero_over_a_default_of_another_year():
    """IIS's sinter (IISSINTER00) takes coke-oven gas at 0.9 in the templates' year column (2010) and at 0 in Romania's
    column, which goes to the base year: with the 2010 base both were 2010 and the 0 was written; with the 2019 base
    the 0 (2019) was matched against the default by year, dropped, and Romania's sinter burnt the default's coke-oven
    gas (a 0.9 PJ dummy: Romania makes none). A lone 0 is still no flow."""
    df = DataFrame(
        [("RO", "IISSINTER00", "INDCOG", 2010, "INPUT", 0.9), ("RO", "IISSINTER00", "INDCOG", 2019, "INPUT", 0.0),
         ("RO", "IISSINTER00", "INDCOK", 2019, "INPUT", 1.8), ("AT", "NEUDEMAND00", "OILRFG", 2019, "INPUT", 0.0),
         ("AT", "IISSINTER00", "INDCOG", 2010, "INPUT", 0.9)],
        columns=["region", "process", "cg", "year", "original_attr", "value"],
    ).assign(module_type="base")
    assert list(transforms._base_zero_flows(df)) == [False, False, False, True, False]
    assert not transforms._base_zero_flows(df.assign(module_type="subres")).any()
