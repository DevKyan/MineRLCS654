# Stage funnel and diagnostics, all result CSVs

[← Back to Results](RESULTS.md)

Output of `compare_results.py` on the eight CSVs in `staged_agent/results/`. It is fully recomputable
(from `staged_agent/`):

    python compare_results.py results/final210.csv results/final210_dqfd.csv results/cmp600_v2.csv results/cmp600_v3.csv \
      results/cmpbc600_v2.csv results/cmpbc600_v3.csv results/relax600_ppo_k3.csv results/relax600_bc_k3.csv

Column names are mapped to the report's run names in [NAMING.md](NAMING.md): `final210` is the final
run, `final210_dqfd` the DQfD find iron run; the other six are the 600–699 cells.

**How to read the rows**

- *reached X*: share of episodes that entered stage X. Reached craft iron = 3 iron ore collected;
  reached find diamond = iron pickaxe made.
- *find iron blocks / iron ore per 1000 steps*: mining rates over all find iron steps, deaths included.
- *get stone failed / reached*: controller failures in get stone. The K3 cells show `0/…`; the K2 cells
  (`_v2`) show the failures the K3 fixes removed.
- *water*, *chop table*, *drop-ins*, *descent*: how often each K3 fix acted (water check and swim to dry
  land; table placed in front or below after chop; drop-in shuffle into the hole; dig to bedrock at the
  start of find diamond). `-` means the CSV predates that column (K2 cells).
- *descent: bedrock/limit/ended* counts every descent that stopped breaking blocks as "bedrock",
  including those that stalled with 0 blocks dug. `final210_report.py` separates them: in the final
  run, 16 reached an unbreakable floor and 4 stalled (20 here), and 4 died on the way.
- *how episodes ended*: the four most common end reasons per run.

```
                                       final210    final210_dqfd        cmp600_v2        cmp600_v3      cmpbc600_v2      cmpbc600_v3  relax600_ppo_k3   relax600_bc_k3
episodes                                    210              210              100              100              100              100              100              100
mean reward                      126.7 +/- 11.4     75.8 +/- 6.3    81.3 +/- 14.1   121.9 +/- 17.6    66.8 +/- 11.2    69.6 +/- 10.4   111.7 +/- 15.9   103.8 +/- 14.2
reached chop                               100%             100%             100%             100%             100%             100%             100%             100%
reached craft_wood                          65%              63%              55%              53%              59%              51%              60%              63%
reached get_stone                           65%              63%              54%              53%              59%              51%              59%              63%
reached craft_stone                         61%              60%              40%              50%              41%              47%              56%              55%
reached find_iron                           60%              59%              40%              50%              40%              45%              55%              55%
reached craft_iron                          14%               3%               8%              18%               4%               3%              11%              11%
reached find_diamond                        11%               2%               7%              12%               4%               3%              10%               7%
diamond                                      0%               0%               0%               0%               0%               0%               0%               0%
steps between logs (median)                  96               98               97               96               88               93               88              100
find_iron steps (total)                 1074789           953824           330980           385123           424944           479647           472759           568989
find_iron blocks / 1000 steps              23.4              6.4             23.0             23.1             16.8             17.1             20.9             17.5
find_iron iron ore / 1000 steps             0.12             0.03             0.11             0.17             0.05             0.06             0.12             0.09
get_stone failed / reached                0/136            0/133            11/54             0/53            17/59             0/51             0/59             0/63
  ...of which gained nothing                  -                -                6                -                8                -                -                -
episodes that met water                   7/210            7/210                -            2/100                -            1/100            0/100            3/100
water escapes: land / gave up               6/2              4/5                -              2/0                -              1/0              0/0              4/0
chop table: front/below/fail            136/0/0          133/0/0                -           53/0/0                -           51/0/0           60/0/0           63/0/0
  ...front, 1st direction                   116              116                -               45                -               46               52               52
  ...front, taken back                   89/136           89/133                -            35/53                -            33/51            32/60            35/63
drop-ins: in / tried                      74/87            66/76                -            25/28                -            30/31            35/38            33/37
descent: bedrock/limit/ended             20/0/4            5/0/0                -            0/0/0                -            0/0/0            0/0/0            0/0/0
  ...blocks dug (median)                     18               49                -                -                -                -                -                -

final210 - how episodes ended:
   78  died
   51  budget used up in chop
   39  time limit
   32  budget used up in find_iron

final210_dqfd - how episodes ended:
  110  budget used up in find_iron
   57  budget used up in chop
   36  died
    5  time limit

cmp600_v2 - how episodes ended:
   33  budget used up in chop
   28  died
   12  budget used up in find_iron
   11  controller failed in get_stone: dig for cobblestone (0 of 11)

cmp600_v3 - how episodes ended:
   37  budget used up in chop
   26  died
   12  no policy for find_diamond
   12  budget used up in find_iron

cmpbc600_v2 - how episodes ended:
   32  budget used up in chop
   19  died
   17  controller failed in get_stone: dig for cobblestone (0 of 11)
   16  time limit

cmpbc600_v3 - how episodes ended:
   41  budget used up in chop
   23  died
   20  time limit
   13  budget used up in find_iron

relax600_ppo_k3 - how episodes ended:
   31  budget used up in chop
   29  died
   15  budget used up in find_iron
   14  time limit

relax600_bc_k3 - how episodes ended:
   29  died
   26  budget used up in chop
   22  time limit
   12  budget used up in find_iron
```
