import csv, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from framework import *
from experiment import split_data,read_data,run

class PipelineTest(unittest.TestCase):
    def test_domain(self):
        self.assertEqual(registered_domain("one.two.example.co.uk"),"example.co.uk")
        self.assertEqual(registered_domain("192.0.2.1"),"192.0.2.1")
    def test_exact_parity(self):
        i=ThreatIndicator("https://secure.example.com/path?a=123","fixture",{})
        self.assertEqual(procedural_extract(i),CorrelationEngine([URLAnalyzer(),DomainAnalyzer()]).analyze(i))
    def test_snapshot(self):
        row={"analysis_at":"2025-01-01T00:00:00Z","snapshot_at":"2025-01-02T00:00:00Z","metadata_source":"fixture","prior_feed_hit":"1"}
        self.assertEqual(passive_features(row)["prior_feed_hit_missing"],1)
        row["snapshot_at"]="2024-12-31T00:00:00Z"
        self.assertEqual(passive_features(row)["prior_feed_hit"],1)
        self.assertEqual(passive_features(row)["prior_feed_hit_missing"],0)
    def test_pipeline(self):
        # Synthetic reserved/example domains for a smoke test only.
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"fixture.csv"
            with path.open("w",newline="") as f:
                w=csv.writer(f);w.writerow(["url","label","source","source_split"])
                for split,num,start in [("train",80,0),("test",40,80)]:
                    for x in range(start,start+num):
                        y=x%2
                        # Invented host strings; no network calls. Use known public suffix.
                        url=f"https://scrf-fixture-unit{x}.com/"+("check/"+str(x)*4 if y else "home")
                        w.writerow([url,y,"synthetic_fixture",split])
                w.writerow(["https://sub.scrf-fixture-unit81.com/duplicate",1,"synthetic_fixture","train"])
            rows,_=read_data(path)
            train,val,test,audit=split_data(rows,2027)
            self.assertEqual(audit["official_train_rows_removed_for_test_domain_overlap"],1)
            out=Path(d)/"out"
            run(SimpleNamespace(input=str(path),output=str(out),seed=2027,bootstrap=10,include_passive=False))
            self.assertTrue((out/"metrics.csv").exists())
            self.assertTrue((out/"audit.json").exists())
if __name__=="__main__": unittest.main()
