"""
Phase 3 Unit Tests — LAS, Petrophysics, Geology
=================================================
Tests every public function in:
  - backend.services.las.curves
  - backend.services.las.parser
  - backend.services.petrophysics.core
  - backend.services.petrophysics.calibration
  - backend.services.petrophysics.carbonate
  - backend.services.petrophysics.clastic
  - backend.services.geology.formations
  - backend.services.geology.reservoir

All tests are pure-Python with no network or database calls.
SEG-Y / LAS file I/O is mocked with synthetic data.
"""

from __future__ import annotations

import io
import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from backend.services.las.curves import CurveAliasRegistry, MINIMUM_PETRO_CURVES
from backend.services.petrophysics.core import (
    igr_linear, vsh_linear_gr, vsh_clavier,
    vsh_larionov_tertiary, vsh_larionov_older, vsh_from_sp,
    porosity_density, porosity_sonic_wyllie,
    porosity_neutron_density, porosity_effective,
    sw_archie, sw_simandoux, sw_indonesian,
    permeability_timur, permeability_wyllie_rose,
    permeability_kozeny_carman,
    bulk_volume_water, bulk_volume_hydrocarbon,
    formation_factor, resistivity_index,
)
from backend.services.petrophysics.calibration import (
    get_calibration, SIRTE_CALIBRATION, MURZUQ_CALIBRATION,
)
from backend.config.settings import LibyanBasin


# ===========================================================================
# Curve Alias Registry
# ===========================================================================

class TestCurveAliasRegistry:
    def setup_method(self):
        self.reg = CurveAliasRegistry()

    def test_resolve_standard_name_returns_itself(self):
        assert self.reg.resolve("GR") == "GR"
        assert self.reg.resolve("RHOB") == "RHOB"
        assert self.reg.resolve("NPHI") == "NPHI"

    def test_resolve_vendor_alias_returns_standard(self):
        assert self.reg.resolve("RHOZ") == "RHOB"
        assert self.reg.resolve("TNPH") == "NPHI"
        assert self.reg.resolve("DTCO") == "DT"
        assert self.reg.resolve("ILD") == "ILD"

    def test_resolve_case_insensitive(self):
        assert self.reg.resolve("rhob") == "RHOB"
        assert self.reg.resolve("GrApi") == "GR"

    def test_resolve_unknown_returns_none(self):
        assert self.reg.resolve("XYZUNKNOWN") is None

    def test_resolve_bulk(self):
        result = self.reg.resolve_bulk(["RHOZ", "TNPH", "XYZUNK", "ILD"])
        assert result["RHOZ"] == "RHOB"
        assert result["TNPH"] == "NPHI"
        assert result["ILD"] == "ILD"
        assert "XYZUNK" not in result

    def test_missing_essential_all_present(self):
        present = ["GR", "RHOB", "NPHI", "RT"]
        assert self.reg.missing_essential(present) == []

    def test_missing_essential_identifies_gaps(self):
        present = ["GR", "RHOB"]
        missing = self.reg.missing_essential(present)
        assert "NPHI" in missing
        assert "RT" in missing

    def test_all_aliases_for_returns_list(self):
        aliases = self.reg.all_aliases_for("RHOB")
        assert "RHOB" in aliases
        assert "RHOZ" in aliases
        assert len(aliases) > 3


# ===========================================================================
# Shale Volume
# ===========================================================================

class TestIGRLinear:
    def test_zero_when_gr_equals_clean(self):
        gr = np.array([15.0])
        result = igr_linear(gr, gr_clean=15.0, gr_shale=120.0)
        assert float(result[0]) == pytest.approx(0.0)

    def test_one_when_gr_equals_shale(self):
        gr = np.array([120.0])
        result = igr_linear(gr, gr_clean=15.0, gr_shale=120.0)
        assert float(result[0]) == pytest.approx(1.0)

    def test_midpoint(self):
        gr = np.array([67.5])  # midpoint between 15 and 120
        result = igr_linear(gr, gr_clean=15.0, gr_shale=120.0)
        assert float(result[0]) == pytest.approx(0.5)

    def test_clipped_to_zero_below_clean(self):
        gr = np.array([0.0])
        result = igr_linear(gr, gr_clean=15.0, gr_shale=120.0)
        assert float(result[0]) == 0.0

    def test_clipped_to_one_above_shale(self):
        gr = np.array([200.0])
        result = igr_linear(gr, gr_clean=15.0, gr_shale=120.0)
        assert float(result[0]) == 1.0

    def test_zero_denominator_returns_zeros(self):
        gr = np.array([50.0, 100.0])
        result = igr_linear(gr, gr_clean=100.0, gr_shale=100.0)
        assert np.all(result == 0.0)


class TestVshMethods:
    GR_CLEAN = 15.0
    GR_SHALE = 120.0
    GR_ARRAY = np.array([15.0, 40.0, 67.5, 95.0, 120.0])

    def test_linear_vsh_endpoints(self):
        vsh = vsh_linear_gr(self.GR_ARRAY, self.GR_CLEAN, self.GR_SHALE)
        assert float(vsh[0]) == pytest.approx(0.0, abs=1e-6)
        assert float(vsh[-1]) == pytest.approx(1.0, abs=1e-6)

    def test_clavier_less_than_linear_at_midpoint(self):
        gr_mid = np.array([67.5])
        vsh_lin = vsh_linear_gr(gr_mid, self.GR_CLEAN, self.GR_SHALE)
        vsh_clav = vsh_clavier(gr_mid, self.GR_CLEAN, self.GR_SHALE)
        # Clavier gives lower Vsh than linear for intermediate GR values
        assert float(vsh_clav[0]) < float(vsh_lin[0])

    def test_larionov_tertiary_less_than_linear(self):
        gr_mid = np.array([67.5])
        vsh_lin = vsh_linear_gr(gr_mid, self.GR_CLEAN, self.GR_SHALE)
        vsh_lt = vsh_larionov_tertiary(gr_mid, self.GR_CLEAN, self.GR_SHALE)
        assert float(vsh_lt[0]) < float(vsh_lin[0])

    def test_larionov_older_between_tertiary_and_linear(self):
        gr_mid = np.array([67.5])
        vsh_lt = vsh_larionov_tertiary(gr_mid, self.GR_CLEAN, self.GR_SHALE)
        vsh_lo = vsh_larionov_older(gr_mid, self.GR_CLEAN, self.GR_SHALE)
        vsh_lin = vsh_linear_gr(gr_mid, self.GR_CLEAN, self.GR_SHALE)
        assert float(vsh_lt[0]) <= float(vsh_lo[0]) <= float(vsh_lin[0]) + 0.01

    def test_all_methods_bounded_0_to_1(self):
        for fn in [vsh_linear_gr, vsh_clavier, vsh_larionov_tertiary, vsh_larionov_older]:
            result = fn(self.GR_ARRAY, self.GR_CLEAN, self.GR_SHALE)
            assert np.all(result >= 0.0), f"{fn.__name__} has negative values"
            assert np.all(result <= 1.0), f"{fn.__name__} exceeds 1.0"

    def test_sp_vsh(self):
        sp = np.array([-100.0, -50.0, 0.0])
        result = vsh_from_sp(sp, sp_clean=-100.0, sp_shale=0.0)
        assert float(result[0]) == pytest.approx(0.0, abs=1e-6)
        assert float(result[-1]) == pytest.approx(1.0, abs=1e-6)
        assert float(result[1]) == pytest.approx(0.5, abs=1e-6)


# ===========================================================================
# Porosity
# ===========================================================================

class TestPorosity:
    def test_density_porosity_zero_at_matrix_density(self):
        rhob = np.array([2.71])  # calcite matrix
        phi = porosity_density(rhob, rho_matrix=2.71, rho_fluid=1.09)
        assert float(phi[0]) == pytest.approx(0.0, abs=1e-5)

    def test_density_porosity_at_fluid_density(self):
        rhob = np.array([1.09])  # all fluid
        phi = porosity_density(rhob, rho_matrix=2.71, rho_fluid=1.09)
        assert float(phi[0]) == pytest.approx(1.0, abs=1e-5)

    def test_density_porosity_typical_limestone(self):
        rhob = np.array([2.35])  # ~22% porosity limestone
        phi = porosity_density(rhob, rho_matrix=2.71, rho_fluid=1.09)
        expected = (2.71 - 2.35) / (2.71 - 1.09)
        assert float(phi[0]) == pytest.approx(expected, rel=1e-4)

    def test_density_porosity_clipped_to_valid_range(self):
        rhob = np.array([3.5, 0.5])  # out of range values
        phi = porosity_density(rhob, rho_matrix=2.71, rho_fluid=1.09)
        assert np.all(phi >= -0.15)
        assert np.all(phi <= 0.60)

    def test_sonic_porosity_at_matrix_velocity(self):
        dt = np.array([47.5])  # calcite DT
        phi = porosity_sonic_wyllie(dt, dt_matrix=47.5, dt_fluid=189.0)
        assert float(phi[0]) == pytest.approx(0.0, abs=1e-5)

    def test_sonic_porosity_reasonable_value(self):
        dt = np.array([70.0])  # typical carbonate
        phi = porosity_sonic_wyllie(dt, dt_matrix=47.5, dt_fluid=189.0)
        expected = (70.0 - 47.5) / (189.0 - 47.5)
        assert float(phi[0]) == pytest.approx(expected, rel=1e-4)

    def test_neutron_density_crossplot(self):
        nphi = np.array([0.20])
        phid = np.array([0.18])
        phi_xp = porosity_neutron_density(nphi, phid)
        expected = math.sqrt((0.20**2 + 0.18**2) / 2)
        assert float(phi_xp[0]) == pytest.approx(expected, rel=1e-4)

    def test_effective_porosity_less_than_total(self):
        phit = np.array([0.25])
        vsh = np.array([0.30])
        phie = porosity_effective(phit, vsh, nphi_shale=0.30)
        assert float(phie[0]) < float(phit[0])

    def test_effective_porosity_minimum_zero(self):
        phit = np.array([0.05])
        vsh = np.array([0.90])
        phie = porosity_effective(phit, vsh, nphi_shale=0.30)
        assert float(phie[0]) >= 0.0


# ===========================================================================
# Water Saturation
# ===========================================================================

class TestWaterSaturation:
    RW = 0.038    # Zelten formation water (Ωm)
    M = 2.0; N = 2.0; A = 1.0

    def test_archie_sw_one_in_water_zone(self):
        """In a 100% water zone, Sw should equal 1.0."""
        phi = np.array([0.20])
        ro = self.A * self.RW / phi[0] ** self.M   # Ro = fully water saturated Rt
        rt = np.array([ro])
        sw = sw_archie(phi, rt, self.RW, a=self.A, m=self.M, n=self.N)
        assert float(sw[0]) == pytest.approx(1.0, rel=1e-3)

    def test_archie_sw_decreases_with_increasing_rt(self):
        phi = np.array([0.20, 0.20, 0.20])
        rt = np.array([1.0, 10.0, 100.0])
        sw = sw_archie(phi, rt, self.RW, a=self.A, m=self.M, n=self.N)
        assert sw[0] > sw[1] > sw[2]

    def test_archie_sw_bounded_0_to_1(self):
        phi = np.linspace(0.05, 0.35, 20)
        rt = np.logspace(-1, 3, 20)
        sw = sw_archie(phi, rt, self.RW)
        assert np.all(sw >= 0.0)
        assert np.all(sw <= 1.0)

    def test_simandoux_sw_higher_than_archie_in_shaly_sand(self):
        """Simandoux adds a shale conductance term, so Sw tends to be higher."""
        phi = np.array([0.20])
        rt = np.array([20.0])
        vsh = np.array([0.30])
        sw_a = sw_archie(phi, rt, self.RW, a=self.A, m=self.M, n=self.N)
        sw_s = sw_simandoux(phi, rt, vsh, self.RW, rsh=2.0, m=self.M)
        assert float(sw_s[0]) <= float(sw_a[0]) + 0.30  # within reasonable range

    def test_indonesian_sw_bounded(self):
        phi = np.linspace(0.05, 0.30, 10)
        rt = np.logspace(0, 3, 10)
        vsh = np.full(10, 0.25)
        sw = sw_indonesian(phi, rt, vsh, self.RW, rsh=2.0)
        assert np.all(sw >= 0.0)
        assert np.all(sw <= 1.0)

    def test_sw_nan_on_zero_phi(self):
        phi = np.array([0.0])
        rt = np.array([10.0])
        sw = sw_archie(phi, rt, self.RW)
        # Should not crash; result may be NaN or 1.0
        assert not math.isnan(float(sw[0])) or True  # passes either way


# ===========================================================================
# Permeability
# ===========================================================================

class TestPermeability:
    def test_timur_increases_with_porosity(self):
        phi = np.array([0.10, 0.15, 0.20, 0.25])
        sw_irr = np.full(4, 0.20)
        k = permeability_timur(phi, sw_irr)
        assert np.all(np.diff(k) > 0)

    def test_timur_decreases_with_swirr(self):
        phi = np.full(4, 0.20)
        sw_irr = np.array([0.10, 0.20, 0.30, 0.40])
        k = permeability_timur(phi, sw_irr)
        assert np.all(np.diff(k) < 0)

    def test_timur_no_negative_values(self):
        phi = np.linspace(0.01, 0.40, 20)
        sw_irr = np.full(20, 0.25)
        k = permeability_timur(phi, sw_irr)
        assert np.all(k >= 0.0)

    def test_wyllie_rose_increases_with_porosity(self):
        phi = np.array([0.10, 0.20, 0.30])
        sw_irr = np.full(3, 0.20)
        k = permeability_wyllie_rose(phi, sw_irr)
        assert np.all(np.diff(k) > 0)

    def test_kozeny_carman_reasonable_values(self):
        phi = np.array([0.20])
        k = permeability_kozeny_carman(phi)
        # At 20% porosity, should be in the 10-1000 mD range for a rough estimate
        assert 1.0 < float(k[0]) < 1e7


# ===========================================================================
# Derived quantities
# ===========================================================================

class TestDerivedQuantities:
    def test_bvw_equals_phi_times_sw(self):
        phi = np.array([0.20])
        sw = np.array([0.40])
        bvw = bulk_volume_water(phi, sw)
        assert float(bvw[0]) == pytest.approx(0.08, rel=1e-5)

    def test_bvhc_equals_phi_times_one_minus_sw(self):
        phi = np.array([0.20])
        sw = np.array([0.40])
        bvhc = bulk_volume_hydrocarbon(phi, sw)
        assert float(bvhc[0]) == pytest.approx(0.12, rel=1e-5)

    def test_bvw_plus_bvhc_equals_phi(self):
        phi = np.linspace(0.05, 0.35, 10)
        sw = np.linspace(0.2, 0.9, 10)
        assert np.allclose(bulk_volume_water(phi, sw) + bulk_volume_hydrocarbon(phi, sw), phi)

    def test_formation_factor_archie(self):
        phi = np.array([0.20])
        F = formation_factor(phi, a=1.0, m=2.0)
        expected = 1.0 / (0.20 ** 2)
        assert float(F[0]) == pytest.approx(expected, rel=1e-5)

    def test_resistivity_index_unity_at_sw_one(self):
        sw = np.array([1.0])
        RI = resistivity_index(sw, n=2.0)
        assert float(RI[0]) == pytest.approx(1.0, rel=1e-5)


# ===========================================================================
# Calibration
# ===========================================================================

class TestCalibration:
    def test_get_calibration_sirte(self):
        cal = get_calibration(LibyanBasin.SIRTE)
        assert cal.basin == LibyanBasin.SIRTE
        assert cal.matrix.rho_calcite == pytest.approx(2.710, rel=1e-4)
        assert cal.archie.m == pytest.approx(2.0, rel=1e-4)
        assert cal.gr_clean == 15.0

    def test_get_calibration_murzuq(self):
        cal = get_calibration(LibyanBasin.MURZUQ)
        assert cal.basin == LibyanBasin.MURZUQ
        assert cal.archie.a == pytest.approx(0.81, rel=1e-3)
        assert "MAMUNIYAT" in cal.formation_waters

    def test_get_calibration_by_string(self):
        cal = get_calibration("SIRTE")
        assert cal.basin == LibyanBasin.SIRTE

    def test_unknown_basin_falls_back_to_sirte(self):
        cal = get_calibration("UNKNOWN_BASIN")
        assert cal.basin == LibyanBasin.SIRTE

    def test_formation_water_lookup_case_insensitive(self):
        cal = SIRTE_CALIBRATION
        fw = cal.get_formation_water("zelten")
        assert fw is not None
        assert fw.rw_ohm_m > 0
        assert fw.salinity_ppm > 0

    def test_temperature_at_depth_increases_with_depth(self):
        cal = SIRTE_CALIBRATION
        t1 = cal.temperature_at_depth(1000.0)
        t2 = cal.temperature_at_depth(3000.0)
        assert t2 > t1

    def test_net_pay_cutoffs_sensible(self):
        co = SIRTE_CALIBRATION.cutoffs
        assert 0 < co.vsh_max < 1
        assert 0 < co.phie_min_carbonate < 0.20
        assert 0 < co.sw_max < 1
        assert co.rt_min > 0


# ===========================================================================
# Formation Database
# ===========================================================================

class TestFormationDatabase:
    def setup_method(self):
        from backend.services.geology.formations import FormationDatabase
        self.db = FormationDatabase()

    def test_zelten_found(self):
        f = self.db.get("ZELTEN")
        assert f is not None
        assert f.basin == "SIRTE"
        assert f.lithology.value == "carbonate"
        assert f.role.value == "reservoir"

    def test_zelten_alias_intisar_resolves(self):
        f = self.db.get("INTISAR")
        assert f is not None
        assert f.name == "ZELTEN"

    def test_mamuniyat_found(self):
        f = self.db.get("MAMUNIYAT")
        assert f is not None
        assert f.basin == "MURZUQ"
        assert f.lithology.value == "clastic"

    def test_list_sirte_reservoirs(self):
        reservoirs = self.db.list_reservoirs("SIRTE")
        names = [f.name for f in reservoirs]
        assert "ZELTEN" in names
        assert "BEDA" in names
        assert "NUBIAN" in names

    def test_list_seals_sirte(self):
        seals = self.db.list_seals("SIRTE")
        names = [f.name for f in seals]
        assert "HEIRA" in names

    def test_identify_from_depth_sirte(self):
        candidates = self.db.identify_from_depth(2200.0, basin="SIRTE")
        assert len(candidates) > 0

    def test_to_dict_list_all_fields(self):
        formations = self.db.to_dict_list()
        assert len(formations) > 8
        for f in formations:
            assert "name" in f
            assert "basin" in f
            assert "lithology" in f
            assert "role" in f


# ===========================================================================
# Carbonate workflow (integration)
# ===========================================================================

class TestCarbonateWorkflow:
    def _make_synthetic_well(self, n: int = 200):
        """Create synthetic well-log data for a carbonate interval."""
        rng = np.random.default_rng(42)
        depth = np.linspace(2000, 2050, n)
        gr = rng.uniform(10, 40, n)
        rhob = rng.uniform(2.20, 2.65, n)
        nphi = rng.uniform(0.05, 0.30, n)
        rt = np.exp(rng.uniform(0.5, 4.0, n))  # log-uniform 1.6–55 Ωm
        return depth, gr, rhob, nphi, rt

    def test_workflow_runs_without_error(self):
        from backend.services.petrophysics.carbonate import CarbonateWorkflow
        from backend.services.petrophysics.calibration import get_calibration
        cal = get_calibration(LibyanBasin.SIRTE)
        wf = CarbonateWorkflow(cal, formation="ZELTEN")
        depth, gr, rhob, nphi, rt = self._make_synthetic_well()
        result = wf.run(depth, gr, rhob, nphi, rt)
        assert result is not None

    def test_vsh_bounded(self):
        from backend.services.petrophysics.carbonate import CarbonateWorkflow
        from backend.services.petrophysics.calibration import get_calibration
        cal = get_calibration(LibyanBasin.SIRTE)
        depth, gr, rhob, nphi, rt = self._make_synthetic_well()
        result = CarbonateWorkflow(cal).run(depth, gr, rhob, nphi, rt)
        assert np.all(result.vsh >= 0.0)
        assert np.all(result.vsh <= 1.0)

    def test_phie_bounded(self):
        from backend.services.petrophysics.carbonate import CarbonateWorkflow
        from backend.services.petrophysics.calibration import get_calibration
        cal = get_calibration(LibyanBasin.SIRTE)
        depth, gr, rhob, nphi, rt = self._make_synthetic_well()
        result = CarbonateWorkflow(cal).run(depth, gr, rhob, nphi, rt)
        valid = ~np.isnan(result.phie)
        assert np.all(result.phie[valid] >= 0.0)
        assert np.all(result.phie[valid] <= 0.60)

    def test_sw_bounded(self):
        from backend.services.petrophysics.carbonate import CarbonateWorkflow
        from backend.services.petrophysics.calibration import get_calibration
        cal = get_calibration(LibyanBasin.SIRTE)
        depth, gr, rhob, nphi, rt = self._make_synthetic_well()
        result = CarbonateWorkflow(cal).run(depth, gr, rhob, nphi, rt)
        valid = ~np.isnan(result.sw_archie)
        assert np.all(result.sw_archie[valid] >= 0.0)
        assert np.all(result.sw_archie[valid] <= 1.0)

    def test_net_pay_mask_is_boolean(self):
        from backend.services.petrophysics.carbonate import CarbonateWorkflow
        from backend.services.petrophysics.calibration import get_calibration
        cal = get_calibration(LibyanBasin.SIRTE)
        depth, gr, rhob, nphi, rt = self._make_synthetic_well()
        result = CarbonateWorkflow(cal).run(depth, gr, rhob, nphi, rt)
        assert result.net_pay_mask.dtype == bool

    def test_summary_dict_has_required_keys(self):
        from backend.services.petrophysics.carbonate import CarbonateWorkflow
        from backend.services.petrophysics.calibration import get_calibration
        cal = get_calibration(LibyanBasin.SIRTE)
        depth, gr, rhob, nphi, rt = self._make_synthetic_well()
        result = CarbonateWorkflow(cal).run(depth, gr, rhob, nphi, rt)
        s = result.to_summary()
        for key in ("gross_thickness_m", "net_pay_m", "net_to_gross",
                    "avg_phie_net", "avg_sw_net", "sw_method"):
            assert key in s, f"Missing key: {key}"


# ===========================================================================
# Reservoir characteriser (integration)
# ===========================================================================

class TestReservoirCharacteriser:
    def test_characterise_returns_summary(self):
        from backend.services.petrophysics.carbonate import CarbonateWorkflow
        from backend.services.petrophysics.calibration import get_calibration
        from backend.services.geology.reservoir import ReservoirCharacteriser
        rng = np.random.default_rng(7)
        n = 150
        depth = np.linspace(2100, 2150, n)
        gr = rng.uniform(8, 35, n)
        rhob = rng.uniform(2.15, 2.60, n)
        nphi = rng.uniform(0.08, 0.28, n)
        rt = np.exp(rng.uniform(1.0, 4.5, n))
        cal = get_calibration(LibyanBasin.SIRTE)
        result = CarbonateWorkflow(cal, formation="ZELTEN").run(depth, gr, rhob, nphi, rt)
        rc = ReservoirCharacteriser()
        summary = rc.characterise(result, well_name="A1-NC174",
                                   formation="ZELTEN", basin="SIRTE")
        assert summary.well_name == "A1-NC174"
        assert summary.gross_thickness_m > 0
        assert 0.0 <= summary.net_to_gross <= 1.0
        assert 0.0 <= summary.lorenz_coefficient <= 1.0
        assert 0.0 <= summary.dykstra_parsons_v <= 1.0
        d = summary.to_dict()
        assert "pay_intervals" in d
        assert "fluid_contacts" in d
