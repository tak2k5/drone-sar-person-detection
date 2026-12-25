import pandas as pd, numpy as np
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",400)
E = pd.read_pickle("code/E2.pkl")
t = E[(E.split == "test") & (E.vis_raw >= 80) & (E.dist == 30)]
for a in (75, 50, 28, 86, 6):
    s = t[t.actor == a]
    print(a, "n", len(s), "s50>=.15:", round((s.s_L_50 >= .15).mean(), 2), "s25>=.15:", round((s.s_L_25 >= .15).mean(), 2), "s10>=.15:", round((s.s_L_10 >= .15).mean(), 2),
          "| s50 any:", round(s.s_L_50.notna().mean(), 2), "s10 any:", round(s.s_L_10.notna().mean(), 2), "median s10:", round(s.s_L_10.median(), 3))
    print(s[["file", "vis_raw", "size1920", "s_L_50", "s_L_25", "s_L_10"]].head(6).to_string())
