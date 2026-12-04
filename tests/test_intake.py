"""Tests for the retro desk and the private intake desk.

Covers the whole second-half brief:

* real mailing time / edition id / recall drive the exposure windows;
* an unmailed test draft is never a public source;
* recall cannot erase an interval that already happened;
* the two landing policies (group hand-over vs. per-resident filing) and the
  single sealed-bin shift;
* consent, handler recusal and proven exposure are all required to file;
* case numbers are private to the resident; notices name nobody and no answer.
"""

import pytest

from privacy_desk.intake import (
    GROUP,
    INDIVIDUAL,
    IntakeDesk,
    IntakeError,
    PaperReport,
    RetroDesk,
    run_acceptance_flow,
    run_recall_demo,
    run_vault_drill,
)
from privacy_desk.model import Constraint, PrivacyError, WeekConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def three_person_config():
    return WeekConfig(
        week_id="R1",
        households=("甲", "乙", "丙"),
        groups={
            "甲版": ("甲",),
            "乙版": ("乙",),
            "丙版": ("丙",),
            "乙丙": ("乙", "丙"),
        },
        protected=("甲", "乙", "丙"),
    )


def singleton_config(person="丁"):
    return WeekConfig(
        week_id="R2",
        households=(person,),
        groups={f"{person}版": (person,)},
        protected=(person,),
    )


# ---------------------------------------------------------------------------
# PaperReport provenance validation
# ---------------------------------------------------------------------------
def test_draft_carries_no_mailing_time():
    with pytest.raises(IntakeError):
        PaperReport(
            report_id="X",
            constraint=Constraint.exact(("甲",), 1),
            mailed_at=2,
            mailed=False,
        )


def test_recall_cannot_precede_mailing():
    with pytest.raises(IntakeError):
        PaperReport(
            report_id="X",
            constraint=Constraint.exact(("甲",), 1),
            mailed_at=5,
            recalled_at=4,
        )


def test_duplicate_edition_rejected():
    retro = RetroDesk(three_person_config())
    retro.register_mailed(
        report_id="A", constraint=Constraint.exact(("甲",), 1), mailed_at=1
    )
    with pytest.raises(IntakeError):
        retro.register_mailed(
            report_id="A", constraint=Constraint.exact(("甲",), 1), mailed_at=2
        )


def test_report_covering_unknown_household_rejected():
    retro = RetroDesk(three_person_config())
    with pytest.raises(IntakeError):
        retro.register_mailed(
            report_id="A", constraint=Constraint.exact(("丁",), 1), mailed_at=1
        )


# ---------------------------------------------------------------------------
# Windows, drafts, recall
# ---------------------------------------------------------------------------
def test_windows_follow_real_mailing_and_recall_times():
    retro = RetroDesk(three_person_config())
    retro.register_mailed(
        report_id="A", constraint=Constraint.exact(("甲",), 1),
        mailed_at=1, recalled_at=4,
    )
    retro.register_mailed(
        report_id="B", constraint=Constraint.exact(("乙",), 0), mailed_at=2
    )
    windows = retro.windows()
    # [1,2): A only; [2,4): A+B; [4,open): B only
    assert [(w.start, w.end) for w in windows] == [(1, 2), (2, 4), (4, None)]
    assert windows[0].visible_report_ids == ("A",)
    assert windows[1].visible_report_ids == ("A", "B")
    assert windows[2].visible_report_ids == ("B",)


def test_draft_never_enters_any_window():
    retro = RetroDesk(singleton_config())
    retro.register_mailed(
        report_id="C1", constraint=Constraint.exact(("丁",), 1), mailed_at=1
    )
    retro.register_draft(
        report_id="C2", constraint=Constraint.exact(("丁",), 1)
    )
    windows = retro.windows()
    assert all("C2" not in w.visible_report_ids for w in windows)
    assert all(w.visible_report_ids == ("C1",) for w in windows)


def test_no_mailed_edition_means_no_window_and_no_exposure():
    retro = RetroDesk(singleton_config())
    retro.register_draft(report_id="C1", constraint=Constraint.exact(("丁",), 1))
    assert retro.windows() == []
    assert not retro.is_exposed("丁")
    assert retro.forced_value("丁") is None


def test_recall_does_not_erase_exposure_that_already_happened():
    r = run_recall_demo()
    assert r.data["visible_while_out"] is True
    assert r.data["visible_after_recall"] is False
    assert r.data["exposure_survives_recall"] is True
    assert r.data["forced_value"] == 1


def test_overlapping_editions_compose_into_forcing_then_relax():
    # {乙,丙} range [1,1] alone leaves 丙 free (0 via 乙=1, or 1 via 乙=0);
    # adding the 乙 singleton exact 0 while they coexist forces 丙=1;
    # recalling the singleton relaxes the state again, but the window that
    # forced 丙 stays on the record.
    retro = RetroDesk(three_person_config())
    retro.register_mailed(
        report_id="BC", constraint=Constraint.range(("乙", "丙"), 1, 1), mailed_at=1
    )
    assert not retro.is_exposed("丙")
    retro.register_mailed(
        report_id="B", constraint=Constraint.exact(("乙",), 0),
        mailed_at=2, recalled_at=5,
    )
    windows = retro.windows()
    # [1,2): BC only -> 丙 not forced; [2,5): both -> 丙 forced; [5,open): BC again
    assert "丙" not in windows[0].forced
    assert windows[1].forced.get("丙") == 1
    assert "丙" not in windows[2].forced
    # but the exposure that happened on [2,5) stays on the resident's record
    assert retro.is_exposed("丙")
    assert retro.forced_value("丙") == 1


def test_contradictory_forced_values_are_rejected():
    retro = RetroDesk(
        WeekConfig(week_id="X", households=("丁",), groups={"g": ("丁",)})
    )
    retro.register_mailed(
        report_id="C1", constraint=Constraint.exact(("丁",), 1),
        mailed_at=1, recalled_at=2,
    )
    retro.register_mailed(
        report_id="C2", constraint=Constraint.exact(("丁",), 0), mailed_at=3
    )
    with pytest.raises(PrivacyError):
        retro.forced_value("丁")


# ---------------------------------------------------------------------------
# Sealed-bin drill: group policy
# ---------------------------------------------------------------------------
def test_group_policy_late_member_holds_up_whole_event():
    r = run_vault_drill(GROUP)
    data = r.data
    filed = {(f["resident"], f["status"]) for f in data["filed"]}
    # 丙's separate, complete event takes the only bin; 甲 and 乙 never confirm
    assert filed == {("丙", "filed")}
    deferred = {f["resident"]: f["reason"] for f in data["deferred"]}
    assert set(deferred) == {"甲", "乙"}
    assert "still missing" in deferred["甲"]
    assert "no sealed bin remains" in deferred["乙"]
    # physical vault: one bin, holding only 丙's event material
    assert list(data["vault"]) == ["密封格-1"]
    assert data["vault"]["密封格-1"]["holder"] == "E-丙"
    assert data["bins_free"] == 0
    assert data["case_numbers"] == ["AN-E-丙-001"]


def test_group_policy_filed_together_share_one_bin_when_stock_allows():
    # with two bins in stock, the 甲/乙 bundle eventually confirms as one unit
    retro = RetroDesk(three_person_config())
    retro.register_mailed(
        report_id="A", constraint=Constraint.exact(("甲",), 1), mailed_at=1
    )
    retro.register_mailed(
        report_id="B", constraint=Constraint.exact(("乙",), 0), mailed_at=1
    )
    desk = IntakeDesk(retro, sealed_bins=2, policy=GROUP)
    desk.register_event("E", ("甲", "乙"))
    desk.grant_consent("甲", "E")
    desk.grant_consent("乙", "E")
    desk.submit(resident="甲", event_id="E", arrived_at=2,
                materials=[("A", "甲证物")])
    rec_b = desk.submit(resident="乙", event_id="E", arrived_at=4,
                        materials=[("B", "乙复本")])
    assert rec_b.status == "filed"
    # both residents filed into the SAME bin (one whole-event bundle)
    jia = next(x for x in desk.arrivals() if x.resident == "甲")
    assert jia.status == "filed" and jia.bins == rec_b.bins
    vault = desk.vault_contents()
    assert len(vault) == 1
    holders = {m["resident"] for m in vault[rec_b.bins[0]]["materials"]}
    assert holders == {"甲", "乙"}


# ---------------------------------------------------------------------------
# Sealed-bin drill: individual policy
# ---------------------------------------------------------------------------
def test_individual_policy_first_complete_resident_takes_the_bin():
    r = run_vault_drill(INDIVIDUAL)
    data = r.data
    filed = {(f["resident"], f["status"]) for f in data["filed"]}
    assert filed == {("甲", "filed")}
    deferred = {f["resident"] for f in data["deferred"]}
    assert deferred == {"丙", "乙"}
    # 甲's single material owns the only bin; the bin isolates 甲's complaint
    assert data["vault"]["密封格-1"]["holder"] == "E-同组/甲"
    assert data["bins_free"] == 0
    assert data["case_numbers"] == ["AN-E-同组-001"]


def test_individual_policy_needs_one_bin_per_material():
    retro = RetroDesk(singleton_config())
    retro.register_mailed(
        report_id="C1", constraint=Constraint.exact(("丁",), 1), mailed_at=1
    )
    retro.register_mailed(
        report_id="C2", constraint=Constraint.exact(("丁",), 1), mailed_at=2
    )
    desk = IntakeDesk(retro, sealed_bins=1, policy=INDIVIDUAL)
    desk.register_event("E", ("丁",))
    desk.grant_consent("丁", "E")
    rec = desk.submit(
        resident="丁", event_id="E", arrived_at=3,
        materials=[("C1", "m1"), ("C2", "m2")],
    )
    # two materials need two isolated bins; a partial fit is never allowed
    assert rec.status == "deferred"
    assert desk.vault_contents() == {}
    # a fresh desk with two bins files both, each in its own bin
    desk2 = IntakeDesk(retro, sealed_bins=2, policy=INDIVIDUAL)
    desk2.register_event("E", ("丁",))
    desk2.grant_consent("丁", "E")
    rec2 = desk2.submit(
        resident="丁", event_id="E", arrived_at=3,
        materials=[("C1", "m1"), ("C2", "m2")],
    )
    assert rec2.status == "filed" and len(rec2.bins) == 2
    assert len(desk2.vault_contents()) == 2


def test_arrival_order_decides_who_gets_the_single_bin():
    # same stock, but 丙 arrives before 甲 -> 丙's complete event wins
    retro = RetroDesk(three_person_config())
    for rid, cov, val in (
        ("A", ("甲",), 1),
        ("B", ("乙",), 0),
        ("C", ("丙",), 0),
    ):
        retro.register_mailed(
            report_id=rid, constraint=Constraint.exact(cov, val), mailed_at=1
        )
    desk = IntakeDesk(retro, sealed_bins=1, policy=INDIVIDUAL)
    desk.register_event("E-同组", ("甲", "乙"))
    desk.register_event("E-丙", ("丙",))
    for resident, event in (("甲", "E-同组"), ("乙", "E-同组"), ("丙", "E-丙")):
        desk.grant_consent(resident, event)
    rid_map = {"甲": "A", "乙": "B", "丙": "C"}
    # 丙 first at slot 2
    rec_c = desk.submit(resident="丙", event_id="E-丙", arrived_at=2,
                        materials=[("C", "丙材料")])
    rec_a = desk.submit(resident="甲", event_id="E-同组", arrived_at=2,
                        materials=[("A", "甲材料")])
    assert rec_c.status == "filed"
    assert rec_a.status == "deferred"
    assert desk.vault_contents()["密封格-1"]["holder"] == "E-丙/丙"


# ---------------------------------------------------------------------------
# The three held authorities: consent, recusal, proven exposure
# ---------------------------------------------------------------------------
def _desk_with_singleton(policy=INDIVIDUAL, bins=2, handler="接案员甲"):
    retro = RetroDesk(singleton_config())
    retro.register_mailed(
        report_id="C1", constraint=Constraint.exact(("丁",), 1), mailed_at=1
    )
    desk = IntakeDesk(retro, sealed_bins=bins, policy=policy, handler=handler)
    desk.register_event("E", ("丁",))
    return retro, desk


def test_filing_requires_resident_consent():
    _, desk = _desk_with_singleton()
    rec = desk.submit(resident="丁", event_id="E", arrived_at=2,
                      materials=[("C1", "m")])
    assert rec.status == "refused" and "consent" in rec.reason
    assert desk.vault_contents() == {}


def test_filing_requires_real_exposure():
    retro = RetroDesk(singleton_config())
    retro.register_draft(report_id="C1", constraint=Constraint.exact(("丁",), 1))
    desk = IntakeDesk(retro, sealed_bins=2, policy=INDIVIDUAL)
    desk.register_event("E", ("丁",))
    desk.grant_consent("丁", "E")
    rec = desk.submit(resident="丁", event_id="E", arrived_at=2,
                      materials=[("C1", "m")])
    assert rec.status == "refused" and "exposure" in rec.reason


def test_recused_handler_cannot_take_evidence():
    _, desk = _desk_with_singleton(handler="唯一经办人")
    desk.grant_consent("丁", "E")
    desk.add_recusal("唯一经办人", "E")
    rec = desk.submit(resident="丁", event_id="E", arrived_at=2,
                      materials=[("C1", "m")])
    assert rec.status == "refused" and "recuse" in rec.reason
    assert desk.vault_contents() == {}


def test_unknown_edition_material_rejected():
    _, desk = _desk_with_singleton()
    desk.grant_consent("丁", "E")
    with pytest.raises(IntakeError):
        desk.submit(resident="丁", event_id="E", arrived_at=2,
                    materials=[("报版-不存在", "m")])


def test_unknown_event_and_non_member_rejected():
    _, desk = _desk_with_singleton()
    with pytest.raises(IntakeError):
        desk.register_event("E2", ("甲",))  # 甲 not in this week's households
    with pytest.raises(IntakeError):
        desk.grant_consent("丁", "不存在的事件")


# ---------------------------------------------------------------------------
# Case numbers are private; notices are anonymous
# ---------------------------------------------------------------------------
def test_only_resident_can_lookup_their_real_case():
    _, desk = _desk_with_singleton()
    desk.grant_consent("丁", "E")
    rec = desk.submit(resident="丁", event_id="E", arrived_at=2,
                      materials=[("C1", "m")])
    receipt = desk.lookup_case(case_number=rec.case_number, requester="丁")
    assert receipt.resident == "丁" and receipt.signature
    with pytest.raises(IntakeError):
        desk.lookup_case(case_number=rec.case_number, requester="旁人")
    with pytest.raises(IntakeError):
        desk.lookup_case(case_number="AN-不存在", requester="丁")


def test_material_basis_traces_back_to_exposure_windows():
    retro = RetroDesk(singleton_config())
    retro.register_mailed(
        report_id="C1", constraint=Constraint.exact(("丁",), 1),
        mailed_at=1, recalled_at=3,
    )
    desk = IntakeDesk(retro, sealed_bins=1, policy=INDIVIDUAL)
    desk.register_event("E", ("丁",))
    desk.grant_consent("丁", "E")
    rec = desk.submit(resident="丁", event_id="E", arrived_at=4,
                      materials=[("C1", "m")])
    basis = desk.material_basis(case_number=rec.case_number, requester="丁")
    assert [w.window_id for w in basis] == ["WIN-001"]
    # third party cannot trace the basis either
    with pytest.raises(IntakeError):
        desk.material_basis(case_number=rec.case_number, requester="旁人")


def test_public_notice_names_no_resident_and_no_answer():
    r = run_vault_drill(GROUP)
    notice = r.data["notice"]
    for token in ("甲", "乙", "丙", "AN-", "密封格-1", "=0", "=1"):
        assert token not in notice


# ---------------------------------------------------------------------------
# End-to-end worked scenarios
# ---------------------------------------------------------------------------
def test_acceptance_flow_all_three_stages():
    r = run_acceptance_flow()
    d = r.data
    # stage 1: really sealed, private receipt queryable only by the resident
    assert d["stage1_case"].startswith("AN-")
    assert len(d["stage1_bins"]) == 2 and d["stage1_signature"]
    assert d["third_party_blocked"] is True
    assert d["stage1_basis_windows"] == ["WIN-001", "WIN-002"]
    # stage 2: the draft changes no window; removing every real source flips
    # the exposure conclusion
    assert d["draft_excluded_from_windows"] is True
    assert d["one_mailed_still_exposes"] is True
    assert d["all_drafts_no_exposure"] is True
    # stage 3: upstream conclusion holds, but the recused sole handler cannot
    # take the evidence
    assert d["stage3_upstream_forced"] == 1
    assert d["stage3_status"] == "refused"
    assert d["stage3_vault_empty"] is True


def test_vault_drill_summary_accounts_for_every_arrival():
    for policy in (GROUP, INDIVIDUAL):
        r = run_vault_drill(policy)
        statuses = [a["status"] for a in r.data["arrivals"]]
        # exactly one filed, two waiting in either policy
        assert statuses.count("filed") == 1
        assert statuses.count("deferred") == 2
        assert statuses.count("refused") == 0
