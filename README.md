# Warsaw Housing Price Analysis

Spatial analysis of residential real estate transactions in Warsaw, combining official transaction records with building footprints, address points, and OpenStreetMap data.

## Warsaw agglomeration (2026-12-25, `aglomeracja_warszawska/`)

Flats and houses within 20 km of the city limits, shown together with Warsaw. Three slides in the report style ->
`aglomeracja_warszawska/output/report/` (01 price per m², 02 house vs flat, 03 share of new flats, plus a PDF).

```
python aglomeracja_warszawska/fetch_rcn_ring.py   # flats + buildings layers in the ring, ~3 min -> data/rcn_*.gpkg
python aglomeracja_warszawska/fetch_basemap.py    # gminas, rivers, main roads (Overpass; 502s are retried, ~10 min)
python aglomeracja_warszawska/build.py            # one set of cleaning rules for city + ring -> output/flats.gpkg, houses.gpkg
python aglomeracja_warszawska/maps.py             # light slides with charts
python aglomeracja_warszawska/fetch_osm.py        # buildings, roads, water from the local poland-latest.osm.pbf (~30 min once)
python aglomeracja_warszawska/dark_maps.py        # dark posters: ridgelines, flat price, house price, new vs resale
#   basemap as ../ceny_wynajem/render.py: paler land, buildings by use, black roads, dots with a same-colour halo
```

The city side is read from `output/rcn_*_warszawa.gpkg` (not refetched). Ring records: 68,188 flat-layer, 84,903 building-layer.
2023-25 after cleaning: flats 77,967 city / 30,597 ring (median 14.8K vs 9.0K PLN/m², new share 46 % vs 64 %); houses 2,854 /
3,252 (median 1.58 M vs 0.90 M PLN).

County quirks (they matter for any further use of suburban RCN):
- Pruszków county (TERYT 1421) has almost no records in the building layer: no houses there.
- Otwock county (1417) has next to nothing before 2025.
- Several gminas stop in spring 2026 (Błonie, Ożarów, Łomianki, Stare Babice); Grodzisk starts in 2024.
  Per gmina and year: `output/analysis/sales_by_gmina_year.csv`.
- Price `"0"` means empty (Legionowo, Nowy Dwór, Otwock): fill from the property price, then the deed price.
- Flats often carry `NIER_PRAWO = wlasnoscNieruchomosciGruntowej` (the share in the land): do not filter on it.
- Semi-detached halves sold as flats count as flats.
- Not done: the price model (building age, access, noise are prepared for the city only).

## Overview (2026-10-25)

Twenty years of Warsaw flat sales (RCN, ~270K in-city flat deeds) attached to buildings, turned into a
constant-quality price per building (`price_index.py`), then explained by location and building features
(`price_drivers.py`). What is left over, the price a place earns beyond what its features predict, is read as
**reputation**. Developer price lists (`offers/`) add what is on sale now; `access/` adds door-to-door transit
travel times (r5py). All findings are associations within a district, not causal effects; ranges come from a
2 km spatial block bootstrap where given.

**Headline findings**
- A constant-quality flat costs 2.2x its 2013 price, but in real terms is only back at the 2008 peak (fig. 01).
- Building age matters most: within the same district vs 1961-90 prefab, 1991-2000 +16 %, 2001-10 +26 %, 2011-20
  +31 %, 2021+ +30 %, pre-war +4.5 % (fig. 03, 18); infill among pre-1961 blocks (420 buildings, now incl. 2021+)
  sells +33 % over its old neighbours (fig. 21).
- Location: -2..-5 % per km walked to the metro; reach to cafés, restaurants and culture +4..+9 % per doubling,
  about as informative as distance to PKiN + metro (fig. 04, 08, 25). Bus/tram frequency adds ~nothing once age
  is known (fig. 05); tram and train noise costs ~2 % per 10 dB, road noise much less (fig. 09).
- Reputation (since 2026-10-25 the model knows the river side): Praga-Północ about -13 %, Wola -6 %, Żoliborz about
  +4.5 % vs the prediction (fig. 06; before the river side Żoliborz looked +15 %: part of it was just the left bank),
  unchanged when café and amenity counts are dropped from the model; central areas are pulling
  away, the two Pragas gain most (fig. 14); estate-level extremes in fig. 15.
- Market behaviour: flips are ~6 per 100 resales since 2021 with a +25 % net markup (fig. 16); new flats on offer ask
  about what a 5-15-year-old flat nearby sells for (fig. 26); 68 % of flats on offer never change price in a year,
  half are still listed after 12 months (fig. 27); new flats shrank from 60 to 47 m² (fig. 29).
- Forward test (fig. 30): reputation measured on 2010-14 resales predicts 2021-25 reputation (r = +0.91 across 43
  neighbourhoods) but not the price change (r = -0.11): stable, so already priced in. What moved the same buildings
  vs Warsaw: pre-war +6 %, 1941-60 +2.5 %, 1991-2010 -5.5 % (the new-build premium wears off), new M2 extension
  station within 800 m +2.9 %; cafés, trees, parks, tram stops ~0.
- Trees: 2025 LiDAR canopy (`trees/lidar_features.py`, `price_drivers.py --trees lidar`) doubles the measured cover
  round buildings but leaves the tree association where it was (~+1 % per 10 points within a district, not
  significant); Copernicus 2018 stays the default (trees/README.md).
- Model choice (`ml_compare.py` -> output/analysis/ml_compare*): same features, spatial CV on 2 km blocks. Linear
  regression 0.53, with district 0.61; random forest 0.56, gradient boosting 0.57, XGBoost 0.59, MLP 0.35, kNN 0.44;
  boosting with coordinates 0.63 (learns places). Double ML tags agree with OLS: trees +1.3 % per 10 pp (OLS +0.9),
  2011-20 vs prefab +26 % (+31), metro -2.2 %/km (-3.5), cafés +2.9 % per doubling (+2.7), road noise ~0.
- Trams vs buses (`tram_test.py` -> output/analysis/tram_test*; access by mode from TransitFrequency's
  `buildings_modes.gpkg`, `price_drivers.py --transit modes`): no tram premium. Walking time to a tram or bus stop,
  departures per mode within 10 min (OLS within district / neighbourhood, double ML): all within about ±1-3 %, none
  holding up in both; metro still -1.4 % per 5 min. New tram lines (Bemowo 2015, Tarchomin 2017, Winnica 2021; 94
  buildings vs 307 in the same districts): resales -0.2 % (-4..+4) vs the district. 2024-25 lines too recent.
- Sample size (2026-10-25): 20,711 buildings have a recorded flat sale; 13,607 have >= 3, 12,546 of them matched the
  old transit file (`buildings_gates`), the new `buildings_modes` matches all. `--min-sales 1` (20,711): tags and
  district reputation barely move (Wilanów +4 -> +10 %: small 1-2-sale buildings, often split houses); kept at 3.
  Default transit source still `gates`: switching to `--transit modes` (+1,061 buildings) means rerunning the figures.
- Building age twins (2026-10-25, `age_check.py` twins()): an undated building takes the decade of its identical-
  footprint neighbours within 600 m (area, perimeter, rectangle sides within 3 %, height within 3 m; >= 2 dated twins,
  >= 75 % agreeing): 54 buildings, 12 priced (e.g. al. Jana Pawła II 20 and Grzybowska 9, Za Żelazną Bramą, 1961-70).
  161 dated buildings disagree with their twins (87 priced, 126 by one decade): flagged twin_conflict, decade kept,
  list in output/analysis/age_twin_conflicts.csv for review. Before the twins, OSM construction-year tags
  (`fetch_osm_dates.py` -> data/osm_building_dates.csv, 545 tagged buildings, 86 % same decade as GIS Expert) date 28
  more (2 priced). First of all, Maksim Pashnin's dates (`fetch_makscape.py`, warsaw.makscape.com: GIS Expert + heritage
  registers incl. post-war reconstruction dates, project documents, flagged secondary sources; no open licence, kept in
  data/makscape/, not in git; credit him and tell him before publishing): 140 undated buildings dated (46 priced,
  e.g. Nowy Świat 53 rebuilt 1950, Res Sacra Miser 1949), 4 re-dated where a register date is >= 20 years from GIS
  Expert's (Filharmonia 1953-55). Then undated buildings with >= 5 developer sales take the decade of the year before the first one
  (completion; 91 % same decade as GIS Expert where both exist): 19 priced (e.g. Górczewska 181, Rayskiego 3).
  New on old plots (infill()): buildings the ~2020 map dates <= 1990 but whose developer sold >= half the flats with no
  resale before, or whose outline the map does not cover, take the completion decade: 64, all priced (43 infill_new,
  e.g. Zagłoby 16; 21 infill_or_renovated behind a pre-war outline, e.g. Kłopotowskiego 11), list in
  output/analysis/age_infill.csv. Flats on sale in developer price lists (on_sale(), offers/): 36 more 2021+ (none
  priced). BDOT10k creation date (bdot_new(), new BUBD_A shapefile, X_DATAUTW): uncertain buildings first drawn in
  the 2022 update (~80 % built 2011+; old ones in it are redraws, so dated buildings are left) -> new: 223 (25
  priced); undated buildings on neither GIS Expert's map nor in that BDOT -> 2021+ (265, none priced, e.g. Smolna
  23). 480 stay unknown (93 priced, mostly Praga-Południe and Śródmieście): GIS Expert's own map has
  them in its "brak danych" layer (checked on the cached tiles, e.g. Nowy Świat 53), not a scraping gap. Not yet propagated: price_drivers.py and the figures
  still need a rerun.
- Blind spot: 19 % of flats are in buildings with no recorded sale, mostly cooperative-right flats that RCN
  does not record (fig. 23).
- Houses (2026-10-27, `houses.py`): the 2021-22 "register gap" for houses was our filter (deeds with an empty
  ownership share, 1,380 of them, now count as 1/1): 6,913 clean house sales (was 5,483) vs 251,896 flat sales. Living
  area is the deed's own where recorded (~15 %), else BDOT10k outline x floors (ratios 1.2 / 1.52 / 1.97 for 1 / 2 / 3
  floors, fitted on 1,115 deeds with both; typical miss 14 % per house, 18 % with one ratio): fig. 35 now covers 14
  districts, Wesoła included (57 sales 2023-26). Fig. 35 is now overlapping curves (house 1.6 M vs flat 0.73 M in total, 9.9K vs 15.0K per m²), fig. 38 maps every house sale. Fig. 39 groups houses in 300 m cells (748 cells with >= 3 sales
  = 83 % of sales). Fig. 31 stays flats only (a smooth surface of 'a typical flat' would be dragged down by house prices per m²).
- Wesoła (2026-10-27): the register holds ~700 unit sales there (517 in the model, 101 buildings, 38 with >= 3 sales,
  80 % of its sales); nothing is lost in matching (46K records outside every district are 1-5 km beyond the city
  limits). `build_viz.py` address fallback ignored the district (key street|number): 43 sales city-wide; now an address
  match must lie within 300 m of the sale's point (takes effect at the next rebuild, untested end to end).
- Flat gap 2017-2020 (2026-10-27): the `budynki` layer holds ~30-36K flat-type deeds a year then (lokale layer: 840-4,361),
  prices equal the lokale layer's for 99 % of 86K deeds in both. But BUD_POW_UZYT there is the whole building's area
  (median 6,200 m², 5 % filled), and there is no flat size, floor or function (garages are in too), so no price per m²:
  not usable in the price model. Possible use: deed counts per building and year only.
- Centrality test (2026-10-27, scratch: R² over 3 fold seeds, sd 0.01): dropping `centre_km` loses nothing (0.589 ->
  0.600); jobs + leisure reach + pre-war fabric + density + amenities give 0.610. But the Praga-Północ gap depends on it:
  -12..-13 % with `centre_km`, -4..-8 % without; Żoliborz +6 -> +2.5 %. Wesoła stays +6..7 % on 38 buildings: shrink or
  grey districts under ~100 buildings. Not adopted yet.

**RCN refresh 2026-12-11/15.** The register had filled in 2026 since the October fetch (Apr 2,916 -> 4,237 deeds, May 762 -> 2,870,
and it now reaches October; the last 2-3 months stay thin from registration lag). Refetched Warsaw with `fetch_rcn.py`: 398,900
flat-layer records (was 393,565) and 397,629 building-layer (was 393,440; the service reports 5,718 more than unique gids).
Rerun: `build_viz.py` -> `price_index.py` (model_input.pkl deleted first; 270,393 sales in the estimation sample, 267,872 after the
4 SD trim, within-R² 0.793, residual SD 0.131) -> `walk_access.py` -> `price_drivers.py` -> `report/build_report.py --rebuild`
(resumed after `summary_advanced.py` needed float features for sklearn's partial dependence) -> `--pl`. Old files kept as
`output/*_before_refresh1211*` and `output/archive/before_refresh1211/` (summary, summary_pl, report). **Folders:** the working
folder to look at is `output/report/` (selected/, selected_pl/, PDFs); `output/summary/` and `output/summary_pl/` were moved to
`output/archive/summary_1215/` and `summary_pl_1215/` (figure scripts recreate them on the next run, build_report reads from them).
Polish captions that contain numbers no longer match `report/pl.py` after the refresh (99 new strings in `_untranslated.txt`,
fall back to English): the translations need updating. Gdańsk refetched into `gdansk/data/` (246,602 flats; 592,893 building-layer
records incl. houses, Oct file kept as `rcn_lokale_gdansk_oct29.gpkg`); rebuilt 2026-12-15: `build_prices.py` (now also writes `output/analysis/*.csv`) -> `maps.py` -> `parse_offers.py` -> `offers.py` -> `report.py`
(copies of Lublin's modules, English only). Short deck in Warsaw's style, 8 slides in `gdansk/output/report/` (`gdansk_flats.pdf`, slides in `src/`):
ridgelines, dots (black roads on slightly lighter land; the basemap roads file stops at x = 467 km, so `gdansk/fetch_roads.py` fetched the west and north strips into `data/roads.gpkg`), sizes, new vs resale, prices over time, districts, flippers, offers; counterparts of
Warsaw's 1, 2, 4-8, 28, 29. 104,033 sales in the model, 8,069 priced buildings, typical flat 12.5K PLN/m². The house layer is fetched but unused.
Gdańsk flat sales per year: ~9-10K until 2023, 4,546 in 2024, 4,002 in 2025, 202 in 2026 (still unexplained). Old model files in `gdansk/output/archive/`.

**Full rerun 2026-10-28 on complete data.** The RCN download used a box that stopped at 21.22 E (city edge 21.27 E): half of
Wesoła and the east of Wawer were missing, and STARTINDEX paging lost and duplicated records. `fetch_rcn.py` now cuts the
(widened) box into cells of <= 4,500 records (one request each), parses nested deed dates (they came back empty before),
and the old files are kept as `output/rcn_*_before_east.gpkg`. Result: 393,565 flat-layer and 393,440 building-layer
records; 265,490 flat sales (was 251,896), 21,337 priced buildings (was 20,711), 14,018 with >= 3 sales (was 13,607);
Wesoła 388 buildings / 171 with >= 3 sales / 2,110 sales (was 101 / 38 / 513). Everything from `build_viz.py` on was rerun
(price index needs its cache `output/cache/model_input.pkl` deleted, it does not notice new data; `access/travel_times.py`
skips when its csv exists: remove or rename `access_am_peak.csv`, it resumes per cell). Out-of-sample R² 0.616 (was 0.600).
**The river side is no longer a model feature** (2026-10-28 evening): right-bank flats sell about 13 % (-16..-10) below similar left-bank ones, but that gap is largely the right bank's reputation, and as a feature it made reputation numbers swing with the data (Praga-Północ -12 -> -5 %) while without it they hardly moved. `price_drivers.py` fits both (`resid_pct` = main, no river side; `resid_pct_river` = with the flag; `output/analysis/river_side.csv`), averaging three block splits. Final reputation (median per district, main / if river side counted): Praga-Północ -10.7 / -4.4, Wola -5.5 / -6.9, Białołęka -4.7 / -1.4, Targówek -4.3 / -1.0, Wesoła (171 buildings) +0.3 / +1.5, Żoliborz +12.0 / +4.7, Wilanów +4.0, Wawer +3.8, Mokotów +3.7; out-of-sample R² 0.616 / 0.633. Fig. 06 shows the with-river numbers as dots. Older bullets below that quote reputation numbers predate this rerun.

**Wording 2026-11-04**: cooperative-right flats are "often missing" from the register (was "never enter": not verified, coverage of spółdzielcze własnościowe prawo varies) on slides 23, 32, r01 and r99; r98 retitled "Some other cities" (no promise of more cities, maps enlarged); r99 "Coming next" -> "Other cities: mapped too"; flat-page map label has a white halo instead of a box.

**Batch 2 polish (2026-11-13)**: question titles on the reputation slides: 25 "Why is Żoliborz dear? Location, then the name", 26 "What's an address worth? Up to 12% by district" (was "either way": slide 27 shows +23% for a neighborhood), 27 "Which neighborhoods beat their prediction? Stary Żoliborz, by 23%" (computed), 28 "Who gained since 2010? The inner city, whatever its name"; 19 "neighbors"; 23 footnote says the map is road and rail, the bars rail only. Plan: post the reputation slides (cover 16, 25-28) next as a smaller post; the factor slides (17-24) later. Slides 20, 21 still have statement titles.

**Polish deck (2026-11-15)**: `python report/build_report.py --pl` reruns the scripts behind all 27 slides of `selected/` with `REPORT_LANG=pl` and copies them 1:1, same numbering, to `output/report/selected_pl/` (`--pl-copy` only copies). How: `style.py` wraps matplotlib's `Text.set_text` so every string goes through `report/pl.py` (exact English string -> Polish, a few regex templates; translations by sense, e.g. "Warszawa w cenach", "Renoma Warszawy: czego model nie przewidzi", reputation = renoma, resale = z drugiej ręki / rynek wtórny) and then Polish number format (17 405, 2,3, 9 tys., 1,6 mln, zł/m²; BDOT10k left alone); `Figure.savefig` is redirected from output/summary/ and output/report/src/ to `summary_pl/` and `src_pl/`, so the English figures are never touched. The sample flat page uses flat_slide.py's own `--lang pl` (public title and subtitle now match the English: no floor, "1 pokój z kuchnią"; label "33 m² przy al. Solidarności") -> output/report/flats/pl/. Keys are the strings as drawn, numbers included: after a data rerun a changed string falls back to English and is listed in `output/summary_pl/_untranslated.txt`. The PL rerun also rewrites flips.gpkg, reputation_time.gpkg, houses.gpkg, offers/data/investments.gpkg, flips_by_year.csv and estates_ranking.csv from the same inputs (checked identical).

**Reputation cover (2026-11-14)**: 44 "Warsaw's reputation: what a model can't predict" (23 pt): two-line subtitle right under the title (a model predicts what flats should cost; "Warm: flats sell for more than the model predicts, cold: for less"), colorbar ends read "worse / better reputation", byline bottom right on this cover only (full-width title); slide 28 "Who gained since 2010? The inner city, whatever its reputation", scatter heading in plain words (no correlation), plain footnote, every district name small at its center, no numbers on the map (`reputation_covers.frame(footnote=...)`). Whole batch 2 is posted as one PDF: `python report/build_report.py --post` writes only `output/report/warsaw_beyond_price_batch2.pdf` (12 slides: cover, factors 17-23, then address, neighborhoods, gained since 2010, district anatomy last as the dense one; selected/ renumbered to match, 16-27). Infill (21) dropped from batch 2; text trimmed on 24 transit access (callout = minutes to the center only), 10 anatomy (subtitle: "how much ... goes with location, transit and the building, and how much is just the name") and 06 (subtitle "Red: flats sell above the model's prediction. Blue: below").

**Pre-posting fixes (2026-11-04)**: r01 headline names the 347 sales without a market label (265,364 = 157,473 + 107,544 + 347); fig. 16 markups for flats bought second-hand only (+24% beyond the market, +28% as paid; flips starting from a developer deed, 1,041 of 4,151, ran +31%: price agreed before completion, flat often unfinished); fig. 23 "The register mostly covers flats in full ownership"; fig. 40 bar panel lifted off the footnote; summary_maps.NUDGE moves the Żoliborz / Praga-Północ labels apart on every outlined map; public flat pages drop the floor ("in an 8-story ... block").

**Fig. 01 (2026-11-04)**: "Gdańsk and Lublin: more soon" removed from the inset (no further city reports planned).

**Batches regrouped (2026-11-04)**: developers (26) and flippers (16) moved to batch 1, after the house slides and before the compass: batch 1 = 15 slides (city, prices, sizes, houses, who you buy from, compass, sample flat, other cities), batch 2 = 13 (night-lights cover, what goes with price, reputation; ends on 14 "The inner city pulled ahead").

**Slide 23 footnote (2026-11-04)**: says "Multi-family buildings only (3+ flats, BDOT10k / OSM)", the coverage universe of coverage.py (BDOT 3+ flats or OSM apartments or >= 3 sales; >= 2 floors, >= 100 m²).

**Data slide r01 (2026-11-04)**: houses (output/houses.gpkg, 6,205 resale + 1,400 new) stacked in paler versions of the same colors, grouped by market: flat resale, house resale, flat new, house new, per year and per district; districts sorted by flats + houses.

**Map labels 2026-11-04**: `style.halo()` (a buffer in the page color) replaces the label boxes in summary_maps.outlines (most maps), the compass, access_preview and coverage; make_map, trees/render_canopy and explain_comparison (not in the deck) still use boxes.

**Final PDFs 2026-11-04**: `output/report/warsaw_in_price_batch1.pdf` (13 slides) and `warsaw_beyond_price_batch2.pdf` (15). Fig. 12 compass redone: "Price compass from the Palace of Culture", the cover's ridgeline colors in 9 quantile bands (each about a ninth of the tiles; a linear scale painted the 14-16K outer rings one blue), each tile = sales-weighted median of its own direction if it has >= 15 priced buildings, else borrows both neighbors (blank only where its own direction has none). The red tile N-NW at 6 km (Marymont / Las Bielański) is real, >= 15 buildings. A first version that always pooled three directions was too smooth.

**Kraków (2026-11-04, `krakow/`)**: copies of the Gdańsk scripts. RCN box 556635,233933,587171,252131 (EPSG:2180) -> `krakow/data/rcn_lokale_krakow.gpkg` (130,437 records; data not in git). The register is thin before 2021 (a few hundred sales a year until 2019, 7K in 2020, ~20K a year 2021-25), so the model uses 2021-26, ERAS (2021-22, 2023-24, 2025-26). Kraków leaves lok_cena_brutto empty in 60K records: filled from nier_cena_brutto, then tran_cena_brutto where the transaction holds one record (2,104 still empty) -> 83,424 flat sales, 9,322 priced buildings (47,558 without the fill). 2025 medians as paid: resale 14,671 PLN/m² (Warsaw 16,428, Gdańsk 12,968). Run from `krakow/`: fetch_districts.py (18 dzielnice, OSM; run from the project root), fetch_buildings.py, build_prices.py, maps.py (scale 10-21K). r98 now shows Kraków on top, Gdańsk and Lublin below, maps auto-cropped. Not in the fig. 01 inflation inset: it starts in 2016.

**Colors 2026-11-04**: r01/r03 new = blue, resale = orange (green tried and dropped the same day; blue/orange stays apart under simulated protan/deutan/tritan vision, dE 97-116). RCN record counts (lokale layer, city bounding boxes, not downloaded): Kraków 130,790, Wrocław 74,331, Gdańsk 190,579 for scale; years unknown until fetched.

**Batch 2 PDF (2026-11-04)**: `output/report/warsaw_beyond_price_batch2.pdf`, slides 14-28 of `selected/` (night-lights cover to flippers), built by `build_report.py` next to batch 1; polish planned for next week.

**Batch 1 = 13 slides (2026-11-04)**: 31, 32, r01, 23 blind spot ("What can't the register see? 1 in 6 flats": cooperative-right flats, e.g. Ursynów 23 % no sale + 24 % few), 01, 40, r02, 38, 39, 35, 12, sample flat, r98 closer. `report/other_cities.py` -> `output/report/src/r98_other_cities.png`: "What other cities would you like to see?", the Gdańsk and Lublin ridgelines (`gdansk/maps.py`, `lublin/maps.py`, rebuilt in Bahnschrift; run from their folders) cropped onto one dark page, each on its own price scale.

**Sample flat, final (2026-11-04)**: slide 11 = `flat_aleja_solidarnosci_129_131_0.png`, an invented 33 m² flat (1 room + kitchen, RCN floor 3) in al. Solidarności 129/131 (1951-60, Wola on the Muranów edge, +2.3 % vs prediction, 55 same-decade buildings within 500 m): ~600K as it is (86 resales), ~615K renovated (12 flips); 18 developer sales nearby in the last year at 28,754 PLN/m², 67% above second-hand (Krochmalna 44, Solidarności 153). Chosen over Dzielna 7A so the timeline shows developer prices. Map label boxed white (public pages: address only); `style.header` shrinks a title (down to 13 pt) that would run into the byline; "an 8-story"; flat_slide % spacing.
Earlier tries:  slide 11 of `selected/` = `output/report/flats/flat_dzielna_7a_0.png`, an invented 47 m² flat (2 rooms + kitchen, RCN floor 3; flat "0" has no sales) in Dzielna 7A, Muranów (1951-60, -0.1 % vs prediction, 76 same-decade buildings within 500 m): ~820K as it is (middle of 110 resales nearby), ~920K renovated (17 flips); nearby second-hand +32 % 2021-26 as paid. Picked over Bagno 7 (first try): Bagno has few look-alike blocks around. Public pages add that price-trend line (the timeline's half-year medians, 2021 on). `flat_slide.py --public` (sample pages): title quotes the two big numbers, same-building note gives the range only (no single sale named), no seller advice; `--label` replaces "street no/flat" in the title. Fixed on all flat pages: "28 m²" not "28.00", "1 room", median line in half-years with >= 8 sales (quarters ran thin and the line stopped mid-2024), and `d["storeys"]` / `{storeys}` restored (the 2026-11-04 American-spelling pass had renamed them inside strings; no other script affected, checked). The "place" page (reputation) waits for batch 2.

**Batch 1 closed 2026-11-04**: `output/report/warsaw_in_price_batch1.pdf` (slides 01-11 of `selected/`, everything before the batch-2 cover). Batch-2 cover = 44 night lights (42 ridgelines, 43 spikes kept as alternatives; other ideas for later: price skyline along the metro lines, one street end to end, ridgelines 2008/2013/2025). Deck-wide: thousands with commas (`style.fmt_int`, `style.pln`; were thin spaces), no space before % in slide text, "×" not "x". Slide 09 "a square meter a third less" (9.9K vs 15.1K; was "35% less" over rounded 10K/15K), slide 06 "What sizes sell where? Small in Praga, big in Wawer", slide 10 "Does direction matter? Up to 20% at the same distance" (southeast 17,427 vs east 14,013, 4-7 km out; the 17,427 matching the old city-wide 2025 figure is a coincidence, checked).

**Posting set 2026-11-04** (`output/report/selected/`, 25 slides, built by `build_report.py` SELECTED): batch 1 "Warsaw, in price" = 31, 32, r01, 01, 40, r02, 38, 39, 35, 12 (compass as the closer); batch 2 "Warsaw, beyond price" = cover 42, then 03, 18, 21, 11, 24, 08, 09, 20, 10, 06, 15, 14, 26, 16. Out: 41 pairs (user), 30 forward test. Batch-2 cover candidates (dark, like 31): `reputation_ridgelines.py` -> 42 (ridgelines of resid_pct, rise above / sink below prediction), `reputation_covers.py` -> 43 spikes (a needle per building, neighbor-averaged over 250 m) and 44 "night lights" glow; 42 is in the set until one is chosen. Slides 03 and 18 now quote one number for new vs prefab: 2011-20 vs 1961-90, +33 % within district (price_drivers_coefficients.csv); 18's map and bars stay as the spread. All slide text in American spelling (strings only; column names like centre_km unchanged); "flat" kept.

**Bahnschrift 2026-11-03**: every figure rebuilt in Bahnschrift (`style.FONT`; static Regular/SemiBold/Bold cut from the Windows variable font into data/fonts/, not in git; → falls back to Segoe UI; no italic). Segoe UI versions in `output/report/archive_2026-11-03/summary_segoe/` (not in git). `output/report/selected/` is now the posting set: the SELECTED slides (25) numbered in story order, no merged PDF (breaks between posts by hand). Fixes found in the full check: fig. 32 subtitle on three lines (ran off the edge), infill "±0%" instead of "-0.0%", fig. 09 "Does noise cost money? A little".

**Selected deck 2026-11-03**: `style.byline()` puts "© 2026 Jacek Gęborys" top right of every slide (via `style.header`; the two dark covers call it themselves). Fig. 01 title no longer says "bubble": "Record prices? In real terms, just past 2008". Fig. 26 subtitle resolves the new-vs-developer puzzle: "You pay for new, not for the developer" (new beats old prefabs, but asks match 5-15-year-old flats). `build_report.py` SELECTED = the user's picks (`output/report/selected/`, untouched) in a buyer's order -> `output/report/selected_ordered/` + `warsaw_flats_selected.pdf` (26 slides): the city (31, 32, r01, 01) -> what you get (40, r02, 38, 39, 35) -> what you pay for (03, 18, 21, 11, 24, 08, 09, 20, 12) -> the name of the place (41, 10, 06, 15, 14) -> who you buy from (26, 16); 30 dropped (repeats 14, Stary Żoliborz +31 % vs 15's +23 %). Sample building for a one-flat page: Bagno 7 (1970s, 84 resales, no developer sales, -1 % vs prediction); alternatives Emilii Plater 55, Grzybowska 16/22.

**Report revision 2026-11-03 (LinkedIn cut, titles with answers)**: every short-deck title now carries its answer ("Is Warsaw in a bubble? As high as 2008, in real terms", "Does new always win? Over the prefabs, yes", "Trees: lovely, but barely priced", "Is buying from a developer a rip-off? Not really", "Why does a twin block cost 40% more? The address", "What's an address worth? Up to 12%, either way", "Will a good address keep gaining? No, it's priced in", "Does flipping pay? +25% in a year, before costs"; fig. 08 "Do cafés raise prices? They follow them"). Fig. 30 upper half is now a slope chart: 47 neighbourhoods' reputation 2010-14 -> 2021-25, coloured inner city / outer left bank / right bank, thick and labelled where |reputation| >= 9 %; headline example Stary Żoliborz (+31 %) and Nowa Praga (-14 %) both gained ~7 % on Warsaw (priced in); driver bars grey (significant dark). Fig. 01 has a small inset hinting at other cities: real price index 2016 -> 2025, Gdańsk x1.5, Warsaw x1.4, Lublin x1.3 (Lublin's register starts 2016; Gdańsk/Lublin from price_m2 / price_m2_2025 in their transactions_adj); its +4 % hero number is labelled 2025 (the line end is mid-2026). Faux-pas fixed: fig. 30 no longer says reputation "predicted prices", fig. 16 footnote (markup as paid vs net of the city index), "%" spacing in titles. Short deck order: cover, bubble, new vs old, trees, developer, twins, address, priced in, flipping, methods. Old slides in `output/report/archive_2026-11-03/` (not in git).

**Report revision 2026-11-02 (LinkedIn cut)**: question titles with one-line answers ("Is Warsaw in a bubble?", "Who's rising now?", "Does new always win?", "Is buying from a developer a rip-off?", "Why does a twin block cost 40 % more?", "What's an address worth?", "Can you get rich buying the next Żoliborz?", "What made old buildings gain?", "Do trees pay?", "Who are the flippers?"). Fig. 30 (original single chart) added to both decks. A 'Who's rising now?' slide and a two-slide split of fig. 30 were tried and reverted the same day (user: hard to read, less pretty). Finding kept: 2013-21 dearer districts rose faster (corr +0.49, Praga-Północ led +75 %), 2023-25 cheaper ones did (corr -0.77). Fixes: 'RCN gap' -> 'data gap' (Lublin's register has 2017-20), house:flat ratio over 2021-25 (1:31, was 1:35 over unequal years), trees/noise subtitles read price_drivers_coefficients.csv (one number across slides), slide 06 headline 'same distance to the centre', methods page cut down with a 'Coming next: Lublin and Gdańsk' teaser. Short deck = 10 slides (`warsaw_flats_short.pdf`), full = 29. Old slides and PDFs in `output/report/archive_2026-11-02/` (not in git).

**Report revision 2026-10-28 (evening)**: deck is now 28 slides (new `pairs.py` -> `41_pairs`: 614 look-alike building pairs matched on decade, height, footprint, metro walk, road noise; median gap 9.5 %, top quarter >= 19 %, four named examples; `output/analysis/pairs.csv`) (blind spot and the two 1-million / family maps dropped, new `40_where_flats_are_big` combines size and rooms into one map). Slide 08 leads with real prices; slide 14 has an example sentence and a zloty column; reputation map without river dots; district anatomy in colour families (reputation grey); bigger maps on cafés, noise, trees, estates, access, offers; flippers slide lighter. Old slides are archived in `output/report/archive_2026-10-28/` (not in git: output/ is untracked). Open: RCN live count is 394,384 flats vs 393,565 local (~820 new deeds), not yet re-fetched; houses slides (09-11), tree/noise/cafe maps and slide 19 (compass) unchanged apart from map size.

**Done 2026-10-28** (plan in `PLAN_FINAL.md`): river side out of the model, thin districts marked in fig. 06, every report footnote at two lines (the audit prints `LONG FOOTNOTE` lines when a script runs), methods page updated, a 15-slide cut `output/report/warsaw_flats_short.pdf` next to the full 29-slide PDF. Still open: slide count decision, a house model (parked).

**Model state (2026-10-25)**: plain-language summary in `MODEL_EXPLAINED.md`; next task (what lies under distance to
PKiN) planned in `PLAN_CENTRALITY.md`. Fig. 31 keeps its original blue-cream-orange-pink ramp (chosen 2026-10-27 over plasma and 10 blue-red-gold variants); fig. 32 uses blue - coral - gold (chosen from five variants; colour-blind safe, brightness rises with price). Transit from TransitFrequency's
`buildings_modes.gpkg` (default; all buildings matched, 13,607 in the model), new features: right bank of the
Vistula (-13.5 % city-wide, no within-district tag: districts never cross the river) and jobs reachable by transit in
the morning peak (`access/`; +0.3 % per doubling within a district). Out-of-sample R² 0.600 (was 0.574); importance of
distance to PKiN 42 -> 24 %. The shared feature list (`summary_maps.FEATURES`, used by figs 05, 06, 08-13, 20, the tram test and model comparison)
now includes `right_bank` and `log2_jobs_transit`; fig. 10 groups: distance to the centre & jobs, side of the river,
green, river & quiet (distance to the Vistula). Ages: GIS Expert + Makscape + OSM + developer sales + infill + BDOT creation date + twins
+ `manual/age_manual.gpkg` (hand dating, 51 so far): 76 priced buildings still unknown. Full rebuild run 2026-10-25.

**The report** (`report/`, the deliverable): 29 slides in story order -> `output/report/NN_*.png` (all 2400 x 3000 px, 300 dpi since 2026-10-28, so a viewer fills the screen with every one) +
`output/report/warsaw_flats.pdf`. `python report/build_report.py` assembles it from built figures; `--rebuild` reruns
the figure scripts first (pipeline order, ~1 h). Principles: one question per slide, title = the answer, at most two
panels, describe before explaining, no model internals on slides (they go to the methods page).
- Opening: 31 price ridgelines, 32 every priced building as a dot
- 1 What's in the data: r01 sales per year / district (new, resale), 23 blind spot
- 2 Sizes: r02 size categories by district + share over time, r03 new vs resale (price as paid, sizes), 29 smaller flats
- 3 Prices: 01 over time, 33 what 1 million buys, 34 room for a family, 38 where houses sell, 39 house price per m² by 300 m cell, 35 house or flat
- 4 What goes with price: 03, 18 age, 21 infill, 08 cafés, 09 noise, 20 trees, 11 transit x price, 12 compass, 24 jobs
- 5 Reputation: 10 district anatomy, 06 reputation map, 15 estates, 14 over time
- 6 Market: 16 flippers, 26 new flats on offer; end: r99 how to read these charts (yardstick flat, sources, limits)
Not in the report (kept in output/summary/): 02, 04, 05, 13, 19, 22, 25, 27, 28, 30, 36.
`report/descriptive.py` builds r01-r03 and r99 (plain counts, shares and prices as paid; no model).
One-flat pages (2026-11-01, `flat_slide.py --street ... --no ... --flat <flat no> [--lang pl]`, Warsaw twin of
`lublin/flat_slide.py`; address only as an argument) -> `output/report/flats[/pl]/flat_<street>_<no>_<flat>.png` (value:
comparables = resales since 2023 within 500 m in same-decade buildings, area +-10 m²; renovated = flips' second legs since
2021) and `..._place.png` (the building's percentile among the 14,018 priced buildings on metro/tram walk, centre, cafés,
green, trees, noise, price; its reputation vs the district; the flat's own sales in today's prices). The flat is found by
its register unit id (`..._BUD.<flat>_LOK`, recorded since ~2021), so its own past sales show up automatically.
Timeline legend: second-hand (same decade), second-hand resold within a year, new from a developer (any building); the
median line skips quarters with < 8 sales. `fetch_rcn.py --bbox xmin,ymin,xmax,ymax --bbox-name <name>` (EPSG:2180) fetches a
small box into `output/rcn_lokale_<name>.gpkg` without touching the city file; checked 2026-11-01: the register still ends
on 2026-04-24, nothing newer published.

**Figures** (`output/summary/`, contact sheet in `00_contact_sheet.png`, built by `contact_sheet.py`)

| # | Figure | Script |
|---|--------|--------|
| 01-03 | prices over time, districts, what drives price | `summary_charts.py` |
| 04 | metro / rail / tram / bus walking distance | `transit_modes.py` |
| 05 | transit frequency | `frequency_story.py` |
| 06, 08, 09, 20 | reputation map, cafés, noise, trees | `summary_maps.py` |
| 10-13 | district anatomy, transit x price, price compass, shape of value | `summary_advanced.py` |
| 14 | reputation over time | `reputation_time.py` |
| 15 | estates | `estates.py` |
| 16 | flippers | `flips.py` |
| 18 | building age | `building_age_story.py` |
| 19 | market rhythms | `market_rhythms.py` |
| 21 | infill | `infill.py` |
| 22 | walk-ups and lifts | `walkups.py` |
| 23 | blind spot (coverage) | `summary_charts.py` |
| 24-25 | transit access, what reach pays | `access/access_preview.py`, `access/gravity_story.py` |
| 26-28 | new flats on offer, asking prices over time, projects map | `offers/offers_story.py`, `offers/history_story.py`, `offers/projects_map.py` |
| 29 | flat sizes and rooms | `flat_sizes.py` |
| 30 | forward test: reputation 2010-14 vs 2021-25, what moved prices | `forward_test.py` |
| 31 | opening map: price ridgelines (dark, "Unknown Pleasures"); since 2026-10-27 includes buildings with 1-2 sales | `price_ridgelines.py` |
| 32 | companion to 31: every building with a recorded sale as a dot (price colour, size = sales; since 2026-10-27 also every house sale as an outlined diamond, price per m² incl. plot, 2025 prices; 20,231 buildings: 1-2 sale ones use their unshrunk value, 480 obvious outliers dropped = more than 65 % above or 40 % below the median of the 8 nearest well-sold buildings within 1 km, `priced_buildings()` in price_ridgelines.py), 2400x3000 | `price_points.py` |
| 33-34 | what 1 million PLN buys (size of 0.9-1.1M resales 2024-26); room for a family (share of 70 m²+ resales, price of a 65-80 m² flat) | `family_flats.py` |
| 36 | where the big flats are: median size and share of 4+ room flats, all sales since 2016, top MSI neighbourhoods | `family_flats.py` |
| 37 | explainer (methods, not in the report): trees = correct for everything else then compare (Wola, as sold vs corrected); reputation = predict without the place then group (Żoliborz vs Praga-Północ) | `explain_comparison.py` |
| 35 | house or flat (redone 2026-10-27): overlapping curves of total price and of price per m², houses vs resold flats in the districts with >= 40 house sales, 2023-26 | `houses.py` |
| 38 | where houses sell: every house sale (green) over every building with a flat sale (grey), sales per year with the register's blind spots (flats 2017-20, houses before 2017) | `house_map.py` |
| 39 | what a house m² costs: median price per m² (plot included, 2025 prices) of house sales per 300 m cell with >= 3 sales (748 cells, 83 % of sales) and by district; house price index from the sales themselves (2017 = 49, 2025 = 100) | `house_cells.py` |

Rerun order after new data: `fetch_rcn.py` / `fetch_geodata.py` -> `price_index.py` -> `walk_access.py` ->
`price_drivers.py` -> figure scripts -> `contact_sheet.py`. Subprojects have their own READMEs or headers:
`access/` (Python 3.12 venv, r5py, portable JDK), `offers/` (dane.gov.pl price lists), `trees/`, `3d/` (Blender).

**Data sources added since the first version:** BDOT10k June 2025 buildings
(`D:/QGIS/bdot_basemap/Warszawa/*OT_BUBD_A.gpkg`; heritage flag ZABYTEK only exists in the Feb 2024 shapefile at
`D:/QGIS/mapy_warszawy_misc/BDOT10k/`), GIS Expert building decades, EEA noise (Lden), Copernicus tree cover,
Geofabrik mazowieckie + WTP/KM/WKD GTFS, dane.gov.pl developer price lists.

## Data Sources

| Source | Records | Auto-fetch | Description |
|--------|---------|------------|-------------|
| **RCN transactions** | ~381K | `fetch_rcn.py` | Closed residential transactions from GUGiK WFS (Rejestr Cen Nieruchomości) |
| **OSM buildings** | ~320K+ | `fetch_geodata.py` | Building footprints + `building:part` with 3D tags (height, levels, roof) via Overpass API |
| **BDOT buildings** | 167K | `fetch_geodata.py` | GUGiK BDOT10k building footprints, June 2025 gpkg from `D:/QGIS/bdot_basemap` (falls back to the opendata download) |
| **Address points** | 127K | `fetch_geodata.py` | Warsaw city WFS address points, partitioned by district |

## Pipeline

```
fetch_rcn.py          ->  output/rcn_lokale_warszawa.gpkg
fetch_geodata.py      ->  data/osm_buildings.gpkg
                      ->  data/bdot_buildings.gpkg
                      ->  data/address_points.gpkg
build_viz.py          ->  output/warsaw_prices_viz.gpkg
                            layer: buildings_all (320K polygons, all with height_m)
                            layer: buildings_prices (26K with median price/m² stats)
                            layer: transactions (297K points + match status)
                            layer: buildings_3d (327K unified: simple + parts, for 3D)
analyze_rcn.py        ->  output/analysis/01-11 PNG charts
                            price distribution, rooms/area, floors, districts,
                            market segments, outliers, micro-apartments,
                            apartments vs houses, price trends, value analysis,
                            repeat sales (52K resale pairs)
price_index.py        ->  output/price_model.gpkg
                            layer: transactions_adj (258K apartment sales + price in 2025 PLN)
                            layer: building_value (20.8K buildings, hedonic "typical flat" value)
                      ->  output/analysis/price_index_quarterly.csv, district_index_annual.csv,
                          model_coefficients.csv
                      ->  output/analysis/12-15 PNG charts
                            quality-adjusted index (nominal + real), adjusted district
                            ranking + district indices, floor premium, size & new-build effects
make_map.py           ->  output/analysis/map_01-06, map_08 PNG maps
                            city overview, district choropleth, center zoom,
                            price/density hexbin, apartment sizes, growth vs city,
                            building-level hedonic value
coverage.py           ->  output/coverage.gpkg (layer building_coverage: 22.9K multi-family buildings,
                          est. flats, recorded sales, coverage class none/thin/ok)
                      ->  output/analysis/coverage_by_district.csv, map_09_coverage.png
price_drivers.py      ->  output/price_drivers.gpkg (layer building_drivers: features, out-of-fold prediction,
                          resid_pct = cheaper/dearer than expected), output/analysis/price_drivers_coefficients.csv,
                          16_price_drivers.png (stage 2: what explains value_2025 across buildings)
walk_amenities.py     ->  output/walk_amenities.gpkg: POIs within a 7-minute walk (560 m on footpaths) per building:
                          food & drink, Żabka, grocery, schools, health, sport & play (bounded Dijkstra per building)
reputation_time.py    ->  output/reputation_time.gpkg + summary/14: within-building resale change 2010-14 -> 2021-25
                          vs the city (no-primary buildings), by hexagon / MSI neighbourhood / district
rcn_clean.py              shared RCN cleaning (build_viz.py, analyze_rcn.py -> price_index.py): drops sales of a share of a
                          flat (nier_udzial 1/2 ...) and flats carrying a multi-flat deed's total price (7.7K records)
fetch_building_age.py ->  output/building_age.gpkg: construction decade per building from GIS Expert's public map
                          (mapy.gis-expert.pl/zabudowa-warszawy; tiles cached in data/raw/, not redistributed; credit them)
building_age_story.py ->  summary/18: price by construction decade, new-vs-prefab premium by place
frequency_story.py    ->  summary/05: TransitFrequency departures within a 5-min walk vs price, all else equal (district
                          and neighbourhood fixed effects) + raw medians new vs older; blind spot moved to summary/23
transit_modes.py      ->  summary/04: price by walking distance to metro / rail / tram / bus, within the same MSI
                          neighbourhood (fixed effects), all else equal; metro and rail only in neighbourhoods with a station
flat_sizes.py         ->  summary/29: median size of flats sold by year (new vs resale), rooms in new flats, price per
                          m² by size (hedonic coefficients), map of median resold-flat size 2021-26
infill.py             ->  output/infill.gpkg + summary/21: 2001-20 buildings among pre-1961 ones (>= 60 % of neighbours within
                          150 m) vs new estates; premium over old neighbours, model residual
walkups.py            ->  summary/22: within-building price by floor for walk-ups (pre-war 3-5 storeys, 1961-90 4-5
                          storeys) vs modern buildings with lifts (2001-20, 4-8 storeys); resales only
market_rhythms.py     ->  summary/19: seasonality, district momentum, company buyers
trees/                    tree cover density (Copernicus 2018) map + per-building features, see trees/README.md
flips.py              ->  output/flips.gpkg + summary/16: flats resold within 14-365 days. Flat = land-register id
                          LOK_ID_LOKALU (attached from raw RCN; 99 % of sales since 2018), before 2018 address+floor+area
                          with resale->resale pairs only (identical new-build flats share that key: false flips)
estates.py            ->  output/analysis/estates_ranking.csv + summary/15: MSI neighbourhoods ranked by mean model
                          residual, empirical-Bayes shrunk (data/msi.gpkg = city WFS layer MSI, 143 areas)
summary_maps.py       ->  output/summary/06, 08, 09: reputation (model residual hex map + by district), cafés
                          (density + price by venue band), noise (EEA road/rail Lden + price by rail-noise band);
                          bars = price net of district and all other features (OLS residual)
summary_advanced.py   ->  output/summary/10-13: district price gap decomposed into feature groups + reputation;
                          bivariate transit x price hex map; polar price compass around PKiN; partial dependence
                          + ICE curves ("shape of value")
summary_charts.py     ->  output/summary/01-05 PNG (4:5 portrait, 1200x1500, carousel-ready): prices over time,
                          districts, what drives price, transit, data blind spot (reads saved outputs only)
transit_story.py      ->  output/analysis/17_transit_price.png (price by departures band: new vs older buildings,
                          older vs their district average)
walk_access.py        ->  output/walk_access.gpkg (network walking distance to metro, tram stop, school, park >= 2 ha;
                          TransitFrequency's Warsaw walking graph loaded read-only, multi-source Dijkstra)
fetch_noise.py        ->  data/noise_{road,rail,air}_lden.tif (EEA END round-4 noise contours, 10 m, EPSG:3035)
fetch_pois.py         ->  data/osm_pois.gpkg (OSM food & drink, shops, schools, health, culture, leisure;
                          via D:/QGIS/osm_basemap/overpass_polite.py, imported read-only)
make_3d.py            ->  output/analysis/map_07_3d_center.png (static, 900 m around PKiN)
                      ->  output/web/warsaw_3d.html (interactive deck.gl, 3 km around PKiN)
style.py                  shared chart theme, palettes, GUS CPI series
web/warsaw_3d_template.html   HTML/JS template the 3D scene data is injected into
```

Run order after fetching: `build_viz.py` -> `price_index.py` -> `analyze_rcn.py`, `make_map.py`, `make_3d.py`.
`price_index.py` caches its input in `output/cache/model_input.pkl`; delete it after refreshing RCN data.

### Hedonic model (`price_index.py`)

`log(price/m²) = building FE + quarter FE + area bin + rooms + floor bin × height class + top floor × height class + primary × era`,
estimated by within-building demeaning, SEs clustered by building (transactions outside a footprint use a 100 m grid cell).
Within-R² 0.65, residual SD 0.18. Quarters with < 300 sales (the 2017–20 RCN gap) are not estimated; the index is
interpolated across them. Building values are empirical-Bayes shrunk toward the district mean. Real prices use
GUS annual CPI (hardcoded in `style.py`; 2025–26 values are estimates — update when GUS publishes).

### 3D price renders (`3d/`, Blender)

Self-contained copy of the Blender pipeline from `D:/QGIS/TransitFrequency/3d` (that project is only
read, never edited): same heights, dark ground and cameras, so price renders pair with the transit ones.

```
python 3d/export_scene.py --name prices_wide --bounds=-7000,-15000,15000,9000 --detail-bounds=-7000,-6500,7000,9000
blender --background --factory-startup --python 3d/build_blend.py -- --name prices_wide --view center
blender --background 3d/scenes/prices_wide/scene.blend --python 3d/render.py -- --view mokotow --out 3d/renders/x.png
```
(`blender` = `C:/Program Files/Blender Foundation/Blender 5.2/blender.exe`.)
- `export_scene.py` (standalone): OSM buildings + parts from `D:/QGIS/osm_basemap/warsaw`, ground layers from
  `D:/QGIS/mapy_warszawy_misc/data/osm`, transit-poster colours hardcoded. Colour = `--set price_m2`:
  hedonic `value_2025` (`price_model.gpkg` / `building_value`) for buildings with >= 3 sales, 11 classes
  (fixed breaks 12K..40K PLN/m²), `PRICE_RAMP` (indigo = cheap ... yellow ~19K ... magenta = 40K+).
  No value = light clay grey (`NODATA_RGB`). Parts take the parent's value. Origin = PKiN, so `3d/views/*.json` fit.
- `build_blend.py`: copy, plus a fix: degenerate/duplicate faces are dropped before the mesh is made
  (`me.validate()` removed them afterwards and shifted every per-face colour: "internal error setting the array").
- `--set reputation`: `resid_pct` from `price_drivers.gpkg` (price vs model prediction), fixed breaks, diverging ramp:
  `python 3d/export_scene.py --name reputation_wide --set reputation --bounds=... --detail-bounds=...` (same bounds).
- `render.py`, `save_view.py`, `views/{center,mokotow,zoliborz}.json`: copies. Scenes + renders are gitignored.

### 3D scenes (`make_3d.py`)

RCN floor numbers start at 1 = ground floor. Every building:part inherits the floor grid of its parent footprint
(so floors are counted from the ground), storey height = height / max(height / 3 m, highest floor sold).
Each storey with sales is coloured by the median time-adjusted price (2025 PLN). The web scene uses no tile
server: streets, rail, parks and the Vistula come from `D:/QGIS/osm_basemap/warsaw/*.gpkg`.

### Two-tier data architecture

`fetch_geodata.py` uses a two-tier approach:
1. **Fetch** full datasets to canonical folders on `D:/QGIS/` (reusable across projects)
2. **Extract** to `ceny_mieszkan/data/` for this project

| Dataset | Canonical location | Source |
|---------|-------------------|--------|
| OSM buildings | `D:/QGIS/osm_basemap/warsaw/buildings.gpkg` | Overpass API |
| BDOT buildings | `D:/QGIS/bdot_basemap/Warszawa/*OT_BUBD_A.gpkg` (June 2025) | GUGiK opendata ZIP |
| Address points | `D:/QGIS/punkty_adresowe/output/punkty_adresowe_warszawa.gpkg` | Warsaw city WFS |

## Usage

```bash
# 1. Fetch transaction data
python fetch_rcn.py

# 2. Fetch/extract spatial reference data
python fetch_geodata.py                    # all sources
python fetch_geodata.py --only osm         # just OSM buildings
python fetch_geodata.py --only bdot        # just BDOT (downloads 78 MB ZIP from GUGiK)
python fetch_geodata.py --only addresses   # just address points
python fetch_geodata.py --force            # re-fetch even if cached
python fetch_geodata.py --extract-only     # skip fetching, just extract from D:/QGIS/

# 3. Build visualization
python build_viz.py
```

## Status

**2026-10-29 (Gdańsk test, `gdansk/`):** separate folder to see whether the Warsaw model holds elsewhere. Run from `gdansk/`:
`fetch_districts.py` (35 dzielnice from OSM) -> `build_prices.py` (RCN flats from `fetch_rcn.py --bbox-name gdansk`, OSM
buildings from BDOT10k (`fetch_buildings.py`, national `D:/QGIS/BODT10k/budynki.shp` cut to the city; the OSM basemap file for Gdańsk stopped at x 468.6 km and missed Osowa, Kokoszki, Matarnia), Warsaw's `price_index.py` functions imported, eras redefined, sales from 2010,
BDOT storeys x 3 m as height) -> `maps.py` (slides 01 ridgelines and 02 dots,
flats only, own colour scale 9-20K; Wyspa Sobieszewska left off) -> `gdansk/output/summary/`. Data and output are not in git.
Result: 104,815 flat sales in the city (99.9 % matched to a building), 8,069 priced buildings, typical flat median 12.5K PLN/m² (2025), index 2.7x 2013.
Gdańsk has no 2017-20 register gap, but 2024-25 hold only ~4-4.5K flat sales a year (vs ~10K before): not yet explained.
RCN service count for the box 248,297 vs 246,343 unique records fetched. Building age (the biggest Warsaw driver) is not
built: next step is the dane.gov.pl set "Budynki oddane do użytkowania w Gdańsku".

**2026-10-31 (Lublin, `lublin/`):** same pattern as `gdansk/`, aiming at a short descriptive deck (no reputation model).
Run from `lublin/`: `fetch_districts.py` (27 dzielnice, OSM admin_level 9) -> `fetch_buildings.py` (BDOT10k, 39,063
buildings, 26,046 residential) -> `build_prices.py` (RCN from `fetch_rcn.py --bbox-name lublin --layer lokale|budynki`, files
moved to `lublin/data/`) -> `fetch_building_age.py` (GIS Expert "zabudowa Lublina": layers `budynki_do_1900`, `rok_1910` ..
`rok_2020`, `budynki_brak_danych`; same tile method as Warsaw; no 2021+ layer). Register quirks: the flat price field
`lok_cena_brutto` is empty in ~99.5 % of Lublin records, the price is in `nier_cena_brutto` (used); records start in 2016.
Floors: RCN floor 1 = ground floor (5-storey BDOT buildings have floors 1-5). Result: 63,825 flat-layer records (service
count 63,967), 44,850 flat sales in the city 2016-26, 95 % in a building, 3,499 priced buildings, typical flat median
9,560 PLN/m² (2025), index 0.50 (2016) -> 1.00 (2025). Within-building: top floor of a 5-storey block (walk-up) -3.1 %
(-4.0..-2.3) vs floor 2 among resales. Planned slides: 01/02 maps, r01 data, sizes, prices over time (real terms), houses,
descriptive cafés / noise / trees (D:/QGIS/lidar/trees) / transit (TransitFrequency `buildings_gates`), flippers, offers, age.
Ages (run 2026-10-31, 3,528 tiles): 26,075 residential + priced buildings sampled; 3,003 of 3,499 priced buildings dated (86 %),
163 in GIS Expert's 'brak danych' layer, 333 drawn in no layer (likely 2021+ or outline mismatch). Przyjaźni 30/32 (Tatary): 1961-70.
Lublin deck (2026-10-31): `lublin/maps.py` (01 ridgelines, 02 dots; scale 7-13K) + `lublin/report.py` (r01 data, r02 coverage,
r03 prices, r04 districts, r05 sizes, r06 new vs resale, r07 age, r08 flippers, r99 methods) -> `lublin/output/report/` and
`lublin_flats.pdf` (11 slides). `build_prices.py` now also writes `output/analysis/price_index_quarterly.csv` and
`district_index_annual.csv`. Findings: typical flat x2.0 as paid / x1.29 real 2017 -> 2025 (Warsaw x2.2 as paid from end-2016); the
register sees 85 % of the floor area of blocks of flats (Stare Miasto 19 %, Śródmieście 61 %); districts roughly doubled (Felin +125 %,
Rury +79 %); buildings before 2000 cost about the same whatever the decade (8.7-9.4K), 2001-10 +4 %, 2011-20 +9 % against the
district; resales dearer than new flats 2019-24, new overtook in 2025. Flips (same land-register id, every Lublin record has one):
Lublin codes developer sales as 'sprzedazBezprzetargowa'; first legs bought new (~45 % of quick resales) are shown apart, since the
developer price was agreed years before. Bought-resale flips 2021-25: 751, 7 per 100 resales, median +31 % as paid; Tatary 18 and
Kalinowszczyzna 16 per 100.
**Lublin full deck (2026-10-31, later):** 18 slides in Warsaw's story order, English and Polish from the same code
(`lublin/common.py`: `T(en, pl)`, light basemap, `rel_bars`). `python report.py [--lang pl] [--all]` (--all reruns maps, houses,
context, offers first) -> `lublin/output/report/lublin_flats.pdf` and `lublin/output/report/pl/lublin_mieszkania.pdf`
(PL maps in `output/summary_pl/`, PL slides in `output/report/src_pl/`). New scripts: `houses.py` (r09 house m² by 300 m cell,
r10 house or flat; 1,187 clean house sales: Lublin TERYT 0663, share n/n, free market or developer 'bezprzetargowa'; area from the
deed ~45 % else BDOT outline x Warsaw ratios), `fetch_context.py` (Warsaw's fetch_pois / fetch_noise pointed at Lublin; amenity
query only, Overpass kept failing on leisure; EEA rail and air maps are empty for Lublin, road only), `context.py` (r11 cafés,
r12 noise, r13 trees from `D:/QGIS/lidar/trees/data/hrl_full/lublin.tif`, r14 transit from TransitFrequency's
`buildings_gates.gpkg` max_trips; bars = typical flat vs its district's median building, no model), `parse_offers.py` (Warsaw
parser imported, town = word 'Lublin'; 8,236 rows, 3,570 distinct flats in 47 investments) and `offers.py` (r15; geocoded by
street from register addresses, 44 located). Findings: no café, tree or transit gradient against the district (all within ~±2 %);
road noise 65 dB+ -3 % (47 buildings); a house costs 2.0x a flat in total, 35 % less per m² (2023-26); developers ask a median
11,460 PLN/m², +9 % over nearby 2011-20 buildings.
Sales-volume slide (2026-11-01, `lublin/volume_slide.py --street ... --no ... [--lang pl]` -> `output/report[/pl]/volume_<street>_<no>.png`):
flats sold per quarter since 2018, Lublin (second-hand bars, new-build line) and round the address (district + 500 m); last quarter
hatched (register to 2026-09-11). Jan-Jun 2026 vs 2025: second-hand Lublin +11 %, Tatary +4 %, 500 m 37 -> 33; new-build +31 %,
still ~25 % below 2023-24. No sign of fewer buyers.
One-flat slide (`lublin/flat_slide.py --street ... --no ... --m2 ... --rooms ... --floor ... [--lang pl]` -> `output/report[/pl]/flat_<street>_<no>.png`):
the address is an argument only, so no private address lives in git. Comparables: resales since 2023 within 500 m, same storeys, +-10 m²
(as-is = middle half, flips excluded); renovated = flips' second legs since 2021, +-20 m²; map of typical-flat values, timeline of nearby sales.

**2026-10-18 (report overhaul):** one deck instead of a growing pile of figures (user: newer charts "obscure what
the dataset holds"). New `report/` folder: build_report.py (slide list, --rebuild pipeline, PDF) and descriptive.py
(r01 data overview, r02 sizes by district and over time = clean redo of analysis/07, r03 new vs resale = redo of
analysis/05, r99 methods page). Trimmed: 24 (evening map and "price model fit" panel dropped, minutes to the centre by
district added), 29 (rooms panel and map dropped), 35 (map dropped), 10 subtitle ("what goes with it", not "causes").
linkedin_pdf.py removed (superseded by report/build_report.py). In the register 2026 holds only deeds registered by
late September (months of lag), not a full year.

**2026-10-18 (buyer's figures):** `family_flats.py` -> summary/33 (1 million PLN buys 49-50 m² in Żoliborz,
Śródmieście, Wola and 74 m² in Wawer; 3,955 resales at 0.9-1.1M 2024-26) and summary/34 (17 % of resales since 2021
are 70 m²+; a 65-80 m² flat costs 0.80M in Rembertów to 1.63M in Żoliborz). Actual sales, resales only (developer
deeds carry older prices). RCN rooms are "izby" (a separate kitchen counts, a kitchen annex does not): fig. 29's room
panel now says so, and size in m² is used for families. Figures dropped from posting by the user: 22 (lift status not
known per building), 02 (needs the benchmark explained). Fig. 36 (successor of analysis/map_05, cleaned, in-city): biggest
flats in Las (Wawer, terraced homes sold as flats, 100 m²), Nadwiśle, Zerzeń, Wyględów, Stegny; many rooms is partly a
prefab layout signal (Piaski: 40 % of flats 4+ izby at a median 47 m²). House sales: `fetch_rcn.py --layer budynki` -> output/rcn_budynki_warszawa.gpkg (386K rows: every transaction
touching a building, mostly flats again; TERYT 1465 = Warsaw, others neighbours; no date field, year from the deed
number). `houses.py` -> output/houses.gpkg + summary/35: single-house deeds (built-up land, 1/1, free market, one
building per deed), 2,272 in 2023-26; usable area recorded in only ~1 deed in 3 (where present ~1.6x footprint), so
per-m² uses those 717, totals use all. Result: in all six districts with enough sales a house costs less per m² than
a resold flat, plot included (Wawer 9.4K vs 13.3K, Białołęka 8.3K vs 12.9K), but a median house costs ~2x a median
flat in total (Wawer 1.35M, 149 m², 360 m² plot). Houses only recorded from 2017; 2021-22 nearly empty. The old
analysis/08 "houses" chart was a heuristic on the flats layer: superseded.

**2026-10-18 (age check):** GIS Expert's map (~2020) has no 2021+ layer; undated buildings fell into the
reference class (1961-90 prefab). `age_check.py` -> output/age_check.gpkg (flag per building) +
output/analysis/age_check_centre.png. Priced buildings: 935 undated with developer sales 2019+ (likely 2021+), 185
undated otherwise, 283 dated <= 1990 with developer sales 2016+ (renovated tenements / attic conversions, or stale
map). Test refit with the two undated groups as own classes: 2011-20 premium +17.5 -> +30.7 %, 2001-10 +18.3 ->
+25.6 %, pre-war +1.2 -> +4.7 %, developer share +20 -> +13 %; metro and cafés unchanged. User checked the centre by eye:
yellow flags right; red mostly genuinely old (kept as dated) except Rotunda na Dynasach, Moderna Powiśle
(Zajęcza 1A), Koszykowa 49A (age_check.OVERRIDES -> 2021+). Applied: age_check.gpkg holds the corrected decade
(2021+ = 2030, unknown = -1, map value kept as decade_gisexpert) and replaces building_age.gpkg in price_drivers,
building_age_story, infill (now 2001+ incl. 2021+), walkups, offers_story; new dummies age_2021_plus, age_unknown
(also in summary_maps.FEATURES). Run order: price_index -> age_check -> price_drivers -> figures. Results: age
premiums as in the overview; metro -3.5 %/km, cafés +2.7 %, reputation Żoliborz +13 %, Praga-Północ -18 %, R² 0.574.

**2026-10-17 (audit before posting):** reputation no longer leaks the district. `price_index.py` also saves the
unshrunk building value (`value_2025_raw`) and its sampling variance (`fe_var`); `price_drivers.py` models the unshrunk
value (the shrunk one was pulled toward the district mean, so thinly sold buildings borrowed their district's level),
weights buildings by 1/(tau² + fe_var) and shrinks the residual toward the model's prediction instead. Effect small:
Żoliborz +15.7 -> +14.1 %, Praga-Północ -18.8 -> -18.3 %. The bigger Żoliborz gap between thinly and heavily sold
buildings is composition (pre-war villas vs new estates), not the method. Robustness: `resid_pct_no_amen` (model
without the walk7_* amenity counts) gives the same district pattern, so cafés do not absorb reputation. Out-of-sample
R² 0.571 (precision-weighted). Listed heritage now +3.5 % within a district (was ~0 on the shrunk target).
Wording: every factor is an association ("buildings with X sell for Y % more than similar ones in the district");
cafés follow wealth as much as they attract it, transit supply is planned and slow to follow demand, so neither
coefficient is a cause. Titles changed (fig. 06, 08, 25); flip markup marked as before renovation, tax and fees.
**Known issue, fig. 27:** 23 % of developer files followed 10+ months never drop a flat (sold flats most likely kept
on the list), so "still for sale after 12 months" and "never changed price" are overstated; not for publication
until those files are excluded. Snapshot of the previous figures: `output/snapshots/2026-10-17/` (untracked).
Same day, later: `forward_test.py` -> summary/30 (Kahneman test: what 2010-14 data knew vs 2021-25; same 2,233
buildings with >= 4 resales in both periods, so older stock only; new M2 stations by opening: central 2015, extensions
2019-22, 800 m straight line). `price_ridgelines.py` -> summary/31, the opening map: Gaussian price surface (350 m) of
value_2025, one line per 250 m row, heights above 12K PLN/m², faded where data is thin and tapered at the city edge and
the Vistula (no cliffs); renders in ~10 min (per-segment colours). `make_map.py` stalled after map_02 (> 30 min on map_03,
legacy exploratory maps): maps 03-09 in output/analysis are from before the fix. Not rebuilt: Blender renders (price colours unchanged; reputation render uses the old residual).
Fig. 30 judged too hard to read for posting (kept as evidence that reputation is stable). Fig. 32
`price_points.py`: same frame and colours as 31, 13.6K priced buildings over all city buildings in grey.
Fig. 31 fix: peak height now needs ~4 priced buildings within ~350 m (was: sales weight), so a lone building
cannot make a mountain (Wawer peak was Planetowa 33 alone: 6 sales, mostly large developer flats, extrapolated
to a 25.5K typical-flat value vs Wawer median 13.8K).
Next: Bemowo metro extension before/after (measure the "before" now); tram to Wilanów as a lead (check dates).

**2026-10-17 (tidy-up):** main pipeline on BDOT10k June 2025 (`fetch_geodata.py` reads the gpkg, maps the 2025
function names to the old codes, drops destroyed buildings: 166.7K; heritage/ZABYTEK still from the Feb 2024
shapefile in `D:/QGIS/mapy_warszawy_misc/BDOT10k/`). Model unchanged in substance: out-of-sample R² 0.571 (was 0.58),
within a district metro -3.4 %/km, cafés x2 +2.8 %, 2011-20 buildings +16.5 % vs prefab. Overview + figure index at the
top of this README; `contact_sheet.py` -> summary/00_contact_sheet.png; shared `save()` retries while a viewer locks the
PNG. 3D: `export_scene.py --set reputation` (model residual, fixed breaks +-3/6/10/15 %, blue-neutral-red) ->
3d/renders/04_reputation_{center,zoliborz}.png. Dropped as the hero image: the diverging ramp's neutral middle is the brightest
class on the dark ground. Hero = `--set price_m2` (`prices_v2`, viridis) with unpriced buildings (offices, shops)
in light clay grey (`NODATA_RGB`, was near-ground dark) -> 3d/renders/05_prices_{center,zoliborz}.png.
Price scale then made explicit: fixed breaks 12K..40K (quantiles had lumped every building >= 21.5K into one
yellow) on `PRICE_RAMP` indigo - teal - green - yellow - amber - orange - red - crimson - magenta (40K+), glow off
(`build_blend.py --glow 0`). Złota 44 and Cosmopolitan now stand out from Śródmieście's 20-25K tenements.

**2026-10-17:** fig. 28 full-page map of all 305 projects on sale (offers/projects_map.py; 20 largest named in
callout columns; projects listed under two street spellings merged); fig. 27 colours swapped (cuts red, raises
blue), coverage note (history datasets = 62 % of flats on offer, asking ~6 % more). Fig. 29 flat sizes: new flats
sold shrank from 60 m² (2006-13) to 47 m² (2025-26), now no bigger than resales (48 m², flat for 20 years); 4+-room
share of new flats fell from ~40 % to ~16 %; under 25 m² costs +20 % per m² vs 45-60 m² in the same building.

**2026-10-16 (night, 2):** asking-price history (offers/fetch_price_history.py, parse_price_history.py,
history_story.py -> summary/27): last snapshot per month of the 675 Warsaw datasets (3,551 files, 3 min); 313
keep history (Sep 2025 - Oct 2026). Files listing one flat several times: latest-dated row wins, undecidable flats
(> 5 % apart) dropped (991). 8,611 flats followed >= 3 months: 68 % never changed price, 25 % pricier (typically
+3 %), 7 % cheaper (-6 %); the same flats +0.5 % over the year; of newly listed flats 49 % are still for sale after
12 months (Kaplan-Meier, leaving = vanishing while the developer keeps publishing). Fig. 25 headline corrected
after a 2 km block bootstrap: café/culture reach explains prices about as well as PKiN + metro distance (beats it
in 38 % of resamples), effect +4..+9 % per doubling; metro -1.7..-5.4 %/km.

**2026-10-16 (night):** offers/offers_story.py -> summary/26 new flats on offer: 8.6K flats in 336 investments,
median 16.6K PLN/m², 50 m²; the median investment asks 3 % less per m² than a 5-15-year-old flat within 1 km
(typical-flat value of 2011-20 buildings); Wola's median (38K) is driven by towers near Rondo Daszyńskiego
(Grzybowska, NOHO Karolkowa, Towarowa 22, Prosta, 30-50K); supply concentrates in Białołęka, Ursus and Wola.
Office cores: ONZ and Central Station merged (37K); five second-tier centres drawn on fig. 24. All map legends and
colour bars moved to the upper right (the empty corner of Warsaw's outline).

**2026-10-16 (late):** developer price lists (offers/): all 13,032 dane.gov.pl datasets fetched in 13.6 min with 8
parallel workers (first version: one request at a time + 0.5 s pause, ~9 h). parse_price_lists.py keeps rows whose
INVESTMENT location is Warsaw: 752 datasets, 37.7K rows, 9.6K distinct flats on offer (median 16.5K PLN/m²,
54 m²). geocode_offers.py places 8.6K (90 %) via the city's address points (5.9K at a house number, 2.8K at the
street's midpoint) -> offers/data/offers_warszawa.gpkg, 204 investments. First comparison: in 33 buildings with
offers and >= 3 developer deeds since 2025, asking is -0.9 % vs deed (IQR -6..+7 %); deeds lag the price agreed
at the preliminary contract by 1-2 years. Access (access/): figures 24-25 rebuilt on BDOT June 2025 + SimCity
categories; office cores Daszyńskiego 68k, ONZ 25k, Służewiec 22k, Central Station 12k; best price
predictor = reach to cafés/restaurants/culture with a 5-min half-life (+6.9 % per doubling within a district).

**2026-10-16 (night):** walk_access.py adds walking distance to rail stations (SKM/KM/WKD/PKP, replaces the
straight-line train_km) and bus stops. Fig. 04 rebuilt (transit_modes.py): the metro lifts whole neighbourhoods
(-3.4 % per km walked, within a district) but inside a neighbourhood with a station the doorstep adds only +1.6 %
(<300 m vs 900-1500 m; +0.8 % at 300-600 m); within 300-600 m of a rail station -2.1 % (track noise); tram and bus
stop distance ~0 (within +-1.5 %). Raw data shows the reverse in Ursynów (newer, quieter buildings lie deeper in the
estates). Old fig. 04 (new vs old by departures) removed from summary_charts.py; output/analysis/17 keeps it.

**2026-10-16 (evening):** district anatomy (fig. 10) splits building age from building form. New: fig. 20 trees
(Copernicus density map; only 30 %+ tree cover within 100 m adds ~+2 %), fig. 21 infill (388 new buildings among
pre-1961 ones sell +32 % over the old buildings next door, model residual +1.6 % vs -0.8 % for new estates; smallest
premium in Praga-Północ +17 %, largest Mokotów/Śródmieście +45 %), fig. 22 walk-ups (top floor of a 4-5-storey block
without a lift -3 % vs the 1st floor, +2.4 % with a lift; ground floors -3 % in old blocks, 0 in new ones).

**2026-10-16 (later):** data cleaning + building age + trees. Shared cleaning removes 2,377 partial-share sales and
5,367 multi-flat deed totals; price_index.py now trims sales > 4 SD from their building's prediction (2,377, 0.9 %)
and refits: within-R² 0.647 -> 0.786. Building age (GIS Expert decades, 92 % of priced buildings) in the model:
out-of-sample R² 0.48 -> 0.58. Within a district vs 1961-90 prefab: 1991-2000 +11 %, 2001-10 +17 %, 2011-20 +17 %,
1941-60 -2 %, pre-war +1 % (n.s.); metro -3.4 %/km walked; bus/tram frequency ~0 once age is in; tree cover within
100 m ~0 beyond parks. Reputation survives age: Żoliborz +15 %, Praga-Północ -19 %. Fig. 18: U-shape by decade
(pre-war +5 %, prefab -7..-11 %, 2011-20 +14 % vs district median); new-vs-prefab premium largest in the centre
(Śródmieście +97 %) and smallest on the edges (+17 %). Fig. 19: seasonality within +-1 %; district leads partly
reverse next year; companies buy ~3 % of flats. Flips: flipped flats that sell again keep the markup (+4.7 % vs the
flipper's price, net of market, 538 flats). Repeat-sales index dropped: since 2021 the same-flat resales are mostly
flips (median gap 248 days), which measures renovation, not the market. Meta canopy height rejected (see trees/).

**2026-10-16 (resumed):** walking-network amenities replace 500 m circles (cafés +3.4 %/doubling within a district,
unchanged -> robust; Żabka no effect; more grocery shops slightly negative = dense estates). Walking searches now
snap only to the main connected component (0.6 % of graph nodes were isolated fragments: 125 buildings reached
nothing). Reputation over time (fig. 14): central areas pull away (Praga-Północ +9.8 %, Wola +8.3 % vs city),
outskirts lose (Ursynów -6.8 %, Ursus -6.3 %); no general catch-up of low-reputation areas (corr +0.04), but the two
Pragas gain most. Estates (fig. 15): Nowa Praga -22 %, Stara Praga -16 %, Muranów -11 %; Stary Żoliborz +23 %,
Służewiec +21 %, Wyględów +20 %. EEA "rail" noise includes trams.
Flippers (fig. 16): 2021-25 about 5.8 flips per 100 resales (2-3 a decade earlier), median markup +30 % (+25 % net of
the market) after ~150 days; flip share correlates +0.57 with a neighbourhood's gain on the city (fig. 14). Building age: not openly available (city WMS
GEODEZJA_BUDYNKI / budynki return no attributes); options = BGiK EGiB request, ask gis-expert, historical orthophotos.

**Paused 2026-10-16.** Wrap-up: `summary_charts.py` -> `output/summary/` (five portrait charts telling the story:
index 2.2x since 2013 but real prices back at the 2008 peak; district ranking of a typical flat; within-district
drivers; transit premium only for new buildings; one flat in five invisible to RCN). Maps & advanced figures
06-13 (`summary_maps.py`, `summary_advanced.py`): reputation residual (Żoliborz +15 %, Praga-Północ -18 % vs
the feature-based prediction), district anatomy, transit x price bivariate map, price compass (4-7 km out: south
16.5k vs east 13.8k, -17 %), shape of value (café effect is a threshold at ~25-40 venues within 500 m; metro
effect beyond ~2.5 km on foot). Building age dropped (not openly available). Possible next steps: residual ("cheaper than expected") map, floor-by-floor Blender
slabs, LinkedIn post.

- RCN data: fetched (381K transactions, last refresh 2026-09-27)
- OSM buildings: 329K features (320K main + 9.3K building:part with full 3D tags)
- BDOT buildings: 166.7K (June 2025 gpkg; destroyed buildings dropped; heritage still from the Feb 2024 shapefile)
- Address points: 127K fetched via district-partitioned WFS (fixed broken pagination)
- Visualization: `build_viz.py` matches 94.9% of residential transactions to OSM buildings (spatial + buffer + address), BDOT fallback for remainder. 26.4K buildings enriched with price stats.
- Analysis: 15 chart sets + 8 maps. All charts share `style.py` (magma-based price ramp, blue↔red diverging for change).
- Key findings (hedonic model, 2026-09-29):
  - A constant-quality flat costs 2.2× its 2013 price nominally, but in real terms is only back to the 2008 bubble peak (~17K PLN/m² in 2025 PLN).
  - Pooled raw medians mis-rank districts: Włochy looks #2 but is #9 once date/flat mix is controlled; Wilanów and Żoliborz rise sharply (Żoliborz #2 at ~19.5K).
  - Within the same building: ground floors −2% vs floors 2–3; tower floors 18+ ≈ +20%; being the top floor has no measurable effect.
  - Studios <25 m² carry +21%/m² vs 45–60 m²; developer (primary) deeds record 18–23% below resales in the same building (deed price agreed at preliminary contract for an unfinished flat).
- 3D: static render + interactive deck.gl scene (13.6K priced storeys in ~3K buildings within 3 km of PKiN).
- District boundaries: official BDOT ADJA_A (`data/districts.gpkg`).
- Fixed 2026-09-29: district ranking mixed eras; "YoY +43%" was a 5-year change across the gap; map_06 change panel was a copy of panel 2; 3D floors were off by one and parts counted from their own base; `build_viz.py` market mapping never matched (`pct_primary` always 0 — re-run `build_viz.py` to refresh that column).
- Coverage audit (`coverage.py`, 2026-10-15): multi-family universe = BDOT10k "3+ flats" or OSM `apartments`
  (or >= 3 recorded sales), inside the city boundary. Flats estimated from footprint x storeys, calibrated on
  1,064 new builds (primary sales ~ all flats): ~127 m² GFA per flat (high: probably not every developer sale
  reaches RCN, so absolute flat counts are low; use them relatively). Results: **19 % of flats sit in buildings with
  no recorded sale, 14 % thin**. Why: RCN holds **no cooperative-right sales** (NIER_PRAWO has only full
  ownership), city-owned/rental blocks rarely sell. Ursynów 23 % none + 24 % thin; Praga-Północ 38 % none;
  Wesoła 79 % none (only 524 sales in 20 years: probably under-recording, unexplained). Matching failures inside
  the city are negligible (86); the ~15K "unmatched" sales lie outside Warsaw (fetch bbox pulls neighbours).
- Plan (2026-10-15): prices in 3D with the Blender pipeline of `D:/QGIS/TransitFrequency/3d`; then a building
  feature table (transit, walk isochrones to parks/schools/metro, age, noise, OSM POIs) and a stage-2 model on
  `value_2025` -> residual "cheaper/dearer than expected" map. Only `coverage == ok` buildings get coloured.
  Leads: Warsaw open-data API (api.um.warszawa.pl, needs a key) had building years; city WFS has
  `ZIELEN_DRZEWA` (tree inventory) and `OBWODY_SZKOL_PODSTAWOWYCH` (school catchments).
- Stage-2 model (`price_drivers.py`, 2026-10-16): 12.7K buildings (>= 3 sales, transit matched by osm_id or nearest
  footprint <= 25 m). Features: transit departures, **network walking distances** (metro, tram, park, school),
  façade noise (EEA road/rail/air Lden, loudest band within 10 m), BDOT heritage (ZABYTEK), centrality, river,
  green area, POIs, building form, developer-sale share. **47.5 % out of sample** (spatial 5-fold CV on 2 km
  blocks) vs 29 % for district alone; OLS + district 52 %. Within a district: new building (developer share)
  +32 %, cafés/bars x2 +3.5 %, -2.1 % per km walked to metro, tram & train noise -2.4 %/10 dB (EEA "rail" includes trams), road noise only -0.5 %,
  green +3.4 %/10 ha, heritage ~0. `--index district` (district price indices instead of the city index) changes
  no coefficient by more than 0.1 pt except first-sale-2015+.
- Transit (`transit_story.py`, chart 17): no premium for bus/tram frequency in older buildings (within a district
  the best-served streets are 3-6 % cheaper: arterials, prefab estates built around bus loops); new
  developments rise +24 % from the least to the best served band (partly centrality). Only 18 % of priced
  buildings have <= 150 departures/day: sparse service mostly means houses, which are outside this sample.
- Matching: 99.97 % of in-city flat sales attach to a building (270,655 of 270,741); 26.8K fetched sales lie in
  neighbouring towns. Cooperative-right sales (spółdzielcze własnościowe prawo) are absent from RCN altogether;
  only flats converted to full ownership appear (the "thin" buildings of the coverage audit).
- Building age: not openly available (BDOT, city GeoServer, KIEG have none; api.um.warszawa.pl dropped it).
  Request to BGiK pending; API key for api.um.warszawa.pl in `.secrets/` (gitignored).
- 3D price renders (`3d/`): quantile classes (12.5k..21k), parts matched to the parent they overlap most
  (Cosmopolitan's podium roof went grey under a separate building=roof canopy), blocks of flats without
  enough sales get a desaturated neighbourhood estimate (median of priced buildings within 300 m, >= 5).
- Not yet done: charts 01–11 still use their original per-chart colours inside the shared theme.

## Notes

- All spatial data uses EPSG:2180 (Poland CS2000 zone 7)
- BDOT WFS requires GUGiK authentication; auto-download uses the same opendata URL pattern as the `pobieracz_danych_gugik` QGIS plugin
- Warsaw address WFS ignores `startIndex` and `bbox` params; workaround uses OGC filter by district + ID-based pagination
