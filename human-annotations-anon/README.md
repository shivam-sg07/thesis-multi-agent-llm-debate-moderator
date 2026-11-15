# Human annotations (anonymised)

These are exports of the turn-level (Study 1) and round/topic-level (Study 2) annotation apps. Annotator names are replaced by stable IDs (A1, A2, …), and every profile column has been removed: age, nationality, status, expertise, familiarity, English level and political leaning. Profiles are reported only in aggregate in the thesis.

`analyze_human_agreement.py` reads this folder when the raw `human-annotations/` folder is not present, and writes `rq3_findings.json` here. The blind cross-condition study's ratings are in `revision/results/blind_study/turn_annotations_anon.csv`.
