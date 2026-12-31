# This code is part of Qiskit.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""Offline tests for QHFSSEigenmodePyaedt gRPC run_epr() via pyEPR.PyaedtDistributedAnalysis."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from qiskit_metal import Dict, designs
from qiskit_metal.renderers.renderer_ansys_pyaedt import (
    hfss_renderer_eigenmode_aedt as em_mod,
)
from qiskit_metal.renderers.renderer_ansys_pyaedt.hfss_renderer_eigenmode_aedt import (
    QHFSSEigenmodePyaedt,
)


def _make_stub_renderer():
    design = designs.MultiPlanar({}, overwrite_enabled=True)
    r = object.__new__(QHFSSEigenmodePyaedt)
    r._design = design
    r._options = Dict()
    r.project_name = "ProjA"
    r.design_name = "DesA"
    r.activate_user_project_design = MagicMock()
    r.epr_junctions = pd.DataFrame(
        [
            {
                "component": 1,
                "name": "rect_jj",
                "aedt_hfss_inductance": 10e-9,
                "aedt_hfss_capacitance": 2e-15,
            }
        ]
    )
    r.current_app = SimpleNamespace(
        project_path="/tmp/proj",
        project_name="ProjA",
        design_name="DesA",
        aedt_version_id="2026.1",
        setup_names=["MyEigSetup"],
        modeler=SimpleNamespace(
            object_names=["JJ_rect_Lj_1_rect_jj", "JJ_Lj_1_rect_jj_"]
        ),
    )
    return r


def _make_fake_epr():
    recorded = {}

    class _FakeProjectInfo:
        def __init__(self, do_connect=True):
            recorded["do_connect"] = do_connect
            self.junctions = {}
            self.dissipative = {}
            self.project_path = ""
            self.project_name = ""
            self.design_name = ""
            self.setup_name = ""
            self.design = None if not do_connect else SimpleNamespace()

        def validate_junction_info(self):
            if self.design is None:
                raise AttributeError(
                    "'NoneType' object has no attribute 'get_variable_names'"
                )
            recorded["com_validated"] = True

        def disconnect(self):
            recorded["com_disconnected"] = True

    class _FakePyaedtDA:
        def __init__(self, project_info, aedt_version, student_version):
            recorded["da_init"] = {
                "setup_name": project_info.setup_name,
                "aedt_version": aedt_version,
                "student_version": student_version,
                "junctions": dict(project_info.junctions),
            }
            self._hfss = None

        def do_EPR_analysis(self, variation="", modes=None):
            recorded["do_epr_call"] = {
                "variation": variation,
                "modes": modes,
                "reused_hfss": self._hfss is not None,
            }

        def to_quantum_analysis(self):
            return _FakeQA("grpc")

    class _FakeQA:
        def __init__(self, source):
            self.data = Dict(source=source)

        def analyze_all_variations(self, cos_trunc=8, fock_trunc=7, print_result=False):
            recorded["qa_analyze"] = {
                "cos_trunc": cos_trunc,
                "fock_trunc": fock_trunc,
                "print_result": print_result,
            }
            return self.data

        def report_results(self, numeric=True):
            recorded["qa_reported"] = numeric

    class _FakeComDA:
        def __init__(self, pinfo):
            recorded["com_da_init"] = True
            self.data_filename = "com"

        def do_EPR_analysis(self, modes=None):
            recorded["com_do_epr"] = {"modes": modes}

    fake_epr = SimpleNamespace(
        ProjectInfo=_FakeProjectInfo,
        PyaedtDistributedAnalysis=_FakePyaedtDA,
        DistributedAnalysis=_FakeComDA,
        QuantumAnalysis=_FakeQA,
        parse_units=lambda s: s,
    )
    return fake_epr, recorded


def test_run_epr_grpc():
    r = _make_stub_renderer()
    fake_epr, rec = _make_fake_epr()

    with patch.object(em_mod, "epr", fake_epr):
        res = r.run_epr(
            cos_trunc=6,
            fock_trunc=6,
            print_result=False,
            variation="Lj_0='10nH'",
            modes=[0, 1],
            student_version=True,
        )

    assert rec["do_connect"] is False
    assert rec["da_init"]["setup_name"] == "MyEigSetup"
    assert rec["da_init"]["aedt_version"] == "2026.1"
    assert rec["da_init"]["student_version"] is True
    assert rec["da_init"]["junctions"]["j0"]["Lj_variable"] == "Lj_0"
    assert rec["da_init"]["junctions"]["j0"]["Cj_farads"] == pytest.approx(2e-15)
    assert rec["do_epr_call"] == {
        "variation": "Lj_0='10nH'",
        "modes": [0, 1],
        "reused_hfss": True,
    }
    assert rec["qa_analyze"] == {"cos_trunc": 6, "fock_trunc": 6, "print_result": False}
    assert res["source"] == "grpc"
    assert "com_disconnected" not in rec


def test_epr_spectrum_analysis_after_grpc_run():
    r = _make_stub_renderer()
    fake_epr, rec = _make_fake_epr()

    with patch.object(em_mod, "epr", fake_epr):
        r.run_epr(print_result=False)
        r.epr_spectrum_analysis(cos_trunc=5, fock_trunc=4, print_result=False)

    assert rec["qa_analyze"] == {"cos_trunc": 5, "fock_trunc": 4, "print_result": False}


def test_render_design_sets_the_junction_variables():
    r = _make_stub_renderer()
    r.current_app._variable_manager = variables = {}
    r.qcomp_ids, r.case = [], 1  # all components
    names = {1: "Q1", 2: "S1", 3: "Q3"}
    r._design = SimpleNamespace(
        _components={i: SimpleNamespace(name=n) for i, n in names.items()},
        ls=MagicMock(),
    )
    r.path_poly_and_junction_with_valid_comps = pd.DataFrame(
        {
            "component": [1, 1, 2, 3],
            "name": ["pad", "rect_jj", "jj_small", "rect_jj"],
            "aedt_hfss_inductance": [None, 10e-9, 8e-9, 6e-9],
            "aedt_hfss_capacitance": [None, 0, 2e-15, 0],
        }
    )
    with patch.object(em_mod.QHFSSPyaedt, "render_design"):
        r.render_design(ignored_jjs=[("Q3", "rect_jj")])

    assert list(variables) == ["Lj_0", "Cj_0", "Lj_1", "Cj_1"]
    assert float(variables["Lj_1"].removesuffix("nH")) == pytest.approx(8)
    assert float(variables["Cj_1"].removesuffix("fF")) == pytest.approx(2)
    assert list(r.epr_junctions["name"]) == ["rect_jj", "jj_small"]


@pytest.mark.parametrize(
    "render_kwargs",
    [
        dict(selection=["Q2"], box_plus_buffer=False),
        dict(ignored_jjs=[["Q1", "rect_jj"]]),
    ],
)
def test_run_epr_uses_only_the_junctions_that_were_drawn(render_kwargs):
    """A real design, drawn into a mock of AEDT. The junction of Q1 is not
    drawn, but run_epr() asked for it."""
    pytest.importorskip("ansys.aedt.core")
    from qiskit_metal.qlibrary.qubits.transmon_pocket import TransmonPocket

    design = designs.MultiPlanar({}, overwrite_enabled=True)
    TransmonPocket(design, "Q1", options=dict(pos_x="-1mm"))
    q2 = dict(pos_x="1mm", aedt_hfss_inductance=8e-9, aedt_hfss_capacitance=2e-15)
    TransmonPocket(design, "Q2", options=q2)
    r = QHFSSEigenmodePyaedt(design, "ProjA", "DesA")
    r.current_app = app = MagicMock(solution_type="Eigenmode", _variable_manager={})
    app.modeler.model_units = "mm"
    r.render_design(**render_kwargs)
    drawn = app.modeler.create_polyline.call_args_list
    app.modeler.object_names = [call.kwargs.get("name") for call in drawn]
    fake_epr, rec = _make_fake_epr()

    with patch.object(em_mod, "epr", fake_epr):
        r.run_epr(print_result=False)  # checks the junctions against the modeler

    variables = app._variable_manager
    assert list(variables) == ["Lj_0", "Cj_0"]
    assert float(variables["Lj_0"].removesuffix("nH")) == pytest.approx(8)
    rects = [jj["rect"] for jj in rec["da_init"]["junctions"].values()]
    assert rects == ["JJ_rect_Lj_2_rect_jj"]


def test_setup_jjs_for_epr_grpc_catches_missing_modeler_objects():
    r = _make_stub_renderer()
    r.current_app.modeler.object_names = ["only_rect"]
    fake_epr, _ = _make_fake_epr()

    with patch.object(em_mod, "epr", fake_epr):
        with pytest.raises(AssertionError, match="JJ_rect_Lj_1_rect_jj"):
            r.run_epr(print_result=False)


def test_run_epr_com():
    r = _make_stub_renderer()
    fake_epr, rec = _make_fake_epr()

    with patch.object(em_mod, "epr", fake_epr):
        res = r.run_epr(use_pyaedt=False, print_result=False, modes=[1])

    assert rec["do_connect"] is True
    assert rec["com_validated"] is True
    assert rec["com_do_epr"] == {"modes": [1]}
    assert rec["com_disconnected"] is True
    assert res["source"] == "com"


def test_real_pyepr_pyaedt_signature_matches_run_epr_call():
    """When pyEPR is installed with PyaedtDistributedAnalysis, confirm its
    signatures match the exact kwargs run_epr() passes."""
    pyepr_mod = pytest.importorskip("pyEPR")
    da_cls = getattr(pyepr_mod, "PyaedtDistributedAnalysis", None)
    if da_cls is None:
        pytest.skip("installed pyEPR does not provide PyaedtDistributedAnalysis")

    import inspect

    init_params = inspect.signature(da_cls.__init__).parameters
    assert "aedt_version" in init_params
    assert "student_version" in init_params
    do_params = inspect.signature(da_cls.do_EPR_analysis).parameters
    assert "variation" in do_params
    assert "modes" in do_params
    assert hasattr(da_cls, "to_quantum_analysis")
