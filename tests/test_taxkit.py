import sys
import tempfile
import unittest
from collections import Counter
from decimal import Decimal as D
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from taxkit import corpus
from taxkit.calc import CalcError, evaluate, format_ops, parse_ops
from taxkit.grade import citations, grade
from taxkit.values import TaxValueError, parse_table


def table(year=2090, scale=1):
    """Made-up numbers, so nothing here can be mistaken for real tax law."""
    amounts = {
        "standard_deduction.single": 7000 * scale,
        "home_sale.limit.single": 90000 * scale,
        "capital_loss.limit": 3300 * scale,
        "fbar.threshold": 12000 * scale,
        "brackets.single": [[10000 * scale, "0.10"], [40000 * scale, "0.20"], [None, "0.30"]],
    }
    return parse_table({"year": year, "status": "synthetic", "values": {k: {"value": v} for k, v in amounts.items()}})


STEPS = [
    {"id": "ti", "fn": "subtract", "args": {"a": 57000, "b": "@tax:standard_deduction.single", "floor_zero": True}},
    {"id": "tax", "fn": "income_tax", "args": {"taxable": "@calc:ti", "brackets": "@tax:brackets.single"}},
]
ITEM = {
    "question": "A single filer has wages of $57,000. What is the tax?",
    "gold": {"steps": STEPS, "answer": "@calc:tax"},
    "required_citations": ["/us/usc/t26/s1", "/us/usc/t26/s63"],
}
INDEX = {"/us/usc/t26/s1", "/us/usc/t26/s1/c", "/us/usc/t26/s63", "/us/usc/t26/s121"}


def answer(steps=STEPS, boxed="@calc:tax", cites="26 U.S.C. § 1(c); 26 U.S.C. § 63", note=""):
    return (
        f"<issue>Tax for a single filer.</issue><authority>{cites}</authority>"
        f"<calculation>{note}\n{format_ops(steps)}\n</calculation>"
        f"<answer>\\boxed{{{boxed}}}</answer>"
    )


class ValuesTest(unittest.TestCase):
    def test_fill_and_missing_key(self):
        self.assertEqual(table().fill("Deduct @tax:standard_deduction.single."), "Deduct 7,000.")
        with self.assertRaisesRegex(TaxValueError, "tax year 2090"):
            table().fill("@tax:standard_deduction.mfj")

    def test_official_values_need_a_source(self):
        obj = {"year": 2090, "status": "official", "values": {"x": {"value": 1}}}
        with self.assertRaisesRegex(TaxValueError, "source"):
            parse_table(obj)


class CalcTest(unittest.TestCase):
    def one(self, fn, **args):
        return evaluate([{"id": "r", "fn": fn, "args": args}], table())["r"]

    def test_brackets(self):
        self.assertEqual(evaluate(STEPS, table())["tax"], D("10000.00"))
        self.assertEqual(self.one("income_tax", taxable=10000, brackets="@tax:brackets.single"), D("1000.00"))
        self.assertEqual(self.one("income_tax", taxable=0, brackets="@tax:brackets.single"), D("0.00"))

    def test_capital_loss_uses_short_term_first(self):
        r = self.one("capital_gains", short=-5000, long=1000, loss_limit="@tax:capital_loss.limit")
        self.assertEqual(
            r,
            {"net": D(-4000), "deductible_loss": D(3300), "carry_short": D(700), "carry_long": D(0), "carry_total": D(700)},
        )

    def test_home_sale(self):
        args = {"gain": 100000, "months_owned": 30, "used_exclusion_recently": False, "limit": "@tax:home_sale.limit.single"}
        self.assertEqual(self.one("home_sale", months_used=24, **args)["taxable"], D(10000))
        short = self.one("home_sale", months_used=23, **args)
        self.assertEqual((short["excluded"], short["check_partial_exclusion"]), (D(0), True))

    def test_wash_sale_and_fbar(self):
        r = self.one("wash_sale", loss=1000, shares_sold=100, replacement_shares=40)
        self.assertEqual((r["disallowed"], r["allowed"]), (D("400.00"), D("600.00")))
        self.assertTrue(self.one("fbar", max_balances=[7000, 6000], threshold="@tax:fbar.threshold")["required"])
        self.assertFalse(self.one("fbar", max_balances=[12000], threshold="@tax:fbar.threshold")["required"])

    def test_bad_steps_raise(self):
        for step in ({"id": "x", "fn": "exec", "args": {}}, {"id": "x", "fn": "total", "args": {"values": "@calc:no"}}, 7):
            with self.assertRaises(CalcError):
                evaluate([step], table())


class OpsTest(unittest.TestCase):
    def test_round_trip_and_rejects(self):
        block = format_ops(STEPS)
        self.assertEqual(evaluate(parse_ops(f"Text.\n{block}</calculation>"), table()), evaluate(STEPS, table()))
        self.assertEqual(parse_ops("No block."), [])
        unclosed = block.rsplit("\n", 1)[0]
        for bad in (f"{block}\n{block}", unclosed, block.replace('"calc"', '"shell"')):
            with self.assertRaises(CalcError):
                parse_ops(bad)


class GradeTest(unittest.TestCase):
    def check(self, response, t=None):
        return grade(response, ITEM, t or table(), INDEX)

    def test_correct_answer_passes_under_any_table(self):
        self.assertTrue(self.check(answer())["passed"])
        self.assertTrue(self.check(answer(), table(2091, 3))["passed"])

    def test_memorized_numbers_fail(self):
        literal = [{"id": "ti", "fn": "subtract", "args": {"a": 57000, "b": 7000}}, STEPS[1]]
        r = self.check(answer(literal))
        self.assertEqual((r["answer"], r["passed"], r["hardcoded"]), (True, False, ["standard_deduction.single"]))
        self.assertFalse(self.check(answer(boxed="10,000"), table(2091, 3))["answer"])

    def test_citation_problems_are_separated(self):
        r = self.check(answer(cites="26 U.S.C. § 1; 26 U.S.C. § 121; 26 U.S.C. § 9999"))["citations"]
        self.assertEqual(r["missing"], ["/us/usc/t26/s63"])
        self.assertEqual(r["irrelevant"], ["/us/usc/t26/s121"])
        self.assertEqual(r["invalid"], ["/us/usc/t26/s9999"])

    def test_malformed_responses_fail_without_raising(self):
        self.assertFalse(self.check("The tax is $10,000.")["format"])
        self.assertTrue(self.check(answer([{"id": "x"}]))["error"])

    def test_citation_parsing(self):
        got = citations("26 USC 121(b)(1), 26 C.F.R. § 1.121-1(a), 26 CFR 1.1(h)-1, 31 C.F.R. § 1010.350.")
        self.assertEqual(got, {"/us/usc/t26/s121/b/1", "26cfr:1.121-1", "26cfr:1.1(h)-1", "31cfr:1010.350"})


USC_XML = """<uscDoc xmlns="urn:x"><meta><docPublicationName>v1</docPublicationName></meta><main><title><num value="26"/>
<subtitle><num value="A"/><chapter><num value="1"/><subchapter><num value="B"/><heading>Income</heading>
<section identifier="/us/usc/t26/s121"><num value="121">§ 121.</num><heading> Home sale</heading>
<subsection identifier="/us/usc/t26/s121/a"><num value="a">(a)</num><heading> Exclusion</heading>
<content><p>See <ref href="/us/usc/t26/s61">section 61</ref>.</p><table><tr><td>A</td><td>5</td></tr></table></content></subsection>
<notes><note topic="amendments"><heading>Amendments</heading><p>OLD LAW</p>
<section identifier="/us/usc/t26/s999"><num value="999"/><content>QUOTED</content></section></note></notes></section>
<section identifier="/us/usc/t26/s122" status="repealed"><num value="122"/><heading>Gone</heading></section>
</subchapter></chapter></subtitle></title></main></uscDoc>"""

CFR_XML = """<R><AMDDATE>Today</AMDDATE><DIV8 N="§ 1.121-1" TYPE="SECTION"><HEAD>§ 1.121-1 Home sale.</HEAD>
<P>(a) <I>General.</I> Text.</P><img src="/graphics/a.gif"/><CITA>[T.D. 1]</CITA></DIV8>
<DIV8 N="§ 1.121-2" TYPE="SECTION"><HEAD>§ 1.121-2 [Reserved]</HEAD></DIV8></R>"""


class CorpusTest(unittest.TestCase):
    def parse(self, xml, fn, *args):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.xml"
            path.write_text(xml, encoding="utf-8")
            stats = Counter()
            return fn(path, 26, *args, stats), stats

    def test_statute_keeps_law_and_drops_notes(self):
        rows, stats = self.parse(USC_XML, corpus.parse_usc, corpus.usc26_scope)
        self.assertEqual([r["section"] for r in rows], ["121"])
        self.assertEqual(rows[0]["text"], "(a) Exclusion\nSee section 61.\n| A | 5 |")
        self.assertEqual(rows[0]["provisions"], ["/us/usc/t26/s121", "/us/usc/t26/s121/a"])
        self.assertEqual((rows[0]["refs"], rows[0]["scope"]), (["/us/usc/t26/s61"], "core"))
        self.assertEqual(stats["skipped_repealed"], 1)

    def test_regulation_links_to_statute(self):
        scope = corpus.cfr26_scope({"/us/usc/t26/s121": "core", "/us/usc/t26/s170": "core"})
        rows, stats = self.parse(CFR_XML, corpus.parse_cfr, scope)
        self.assertEqual(rows[0]["text"], "(a) General. Text.\n[IMAGE a.gif]")
        self.assertEqual((rows[0]["statute"], rows[0]["has_image"]), ("/us/usc/t26/s121", True))
        self.assertEqual(stats["skipped_reserved"], 1)
        self.assertEqual(scope("1.170A-11"), ("core", "/us/usc/t26/s170"))


if __name__ == "__main__":
    unittest.main()