# Paving Kenya: Road Upgrades, Market Access, and Forests, 2010 to 2024

Final project proposal for **Ec/IDS 103: Spatial Data Science for Economics and Policy** at Caltech (Fall 2026).
The course covers how economists build new spatial data from satellite imagery, historical maps, and machine
learning, and then use that data for credible policy evaluation.

**[Read the proposal (PDF)](product/proposal.pdf)** · **[View the slides (PDF)](product/slides.pdf)**

<p align="center">
  <img src="product/images/fig1_network_map.png" width="460" alt="Kenya's main road network, with OSM recorded upgrades, planned corridors, and satellite checked sample segments">
</p>

## The question

Since 2010 Kenya has paved roads on a large scale, mostly with borrowed money. Some of those roads run past the
Mau, Mt. Kenya, and coastal forests. This proposal asks:

> Did Kenya's 2010 to 2024 road paving raise local economic activity at the expense of forest cover, and where?
> Could the same budget, spent on different roads, have produced more growth with less forest loss?

Two measurement problems sit in the way. There is no reliable record of when African roads were paved, and the
standard forest dataset does not measure deforestation directly. Most of the project goes into fixing both before
any estimation.

## 1. Building a road panel

OpenStreetMap's edit history gives about 1,191 km of roads whose surface tag changed from unpaved to paved. But
those are edit dates, not paving dates. To check them, I trained a classifier on Landsat imagery to tell asphalt
from dirt, then ran it on 269 sampled road segments in 2010 and 2024. It agrees with current OSM tags 76% of the
time out of sample. Only 62% of the recorded upgrades are confirmed, and many roads tagged paved with no recorded
change look like upgrades that OSM missed.

![Road panel: OSM history, satellite classification, and Landsat image chips](product/images/fig2_road_panel.png)

## 2. Market access under different road panels

For each 5 km grid cell (23,462 cells), market access sums the population of every other cell, discounted by
travel time over the road network. Comparing the 2024 network with a 2010 network where upgrades are undone gives
the change caused by paving. The result depends heavily on the road panel. Adding the upgrades OSM misses roughly
doubles the gain, and treating OSM as a true construction history inflates it by more than 100 times.

![Change in market access under three road panels](product/images/fig3_ma_change.png)

## 3. Outcomes

Hansen forest loss has breaks in its time series and counts plantation harvests as deforestation, so I track
several outcomes side by side: nightlights, built-up area, population, and two forest measures. Near upgraded
roads, nightlights and built-up area grew faster and population grew more slowly. Both forest measures say forests
did relatively worse near roads, but they disagree on whether forest was actually lost.

![Hansen loss over time, and economic and forest outcomes by distance to upgraded roads](product/images/fig4_outcomes.png)

## Research design

The proposal combines three pieces:

- a **land rent model** that explains why roads can raise or lower clearing, depending on crop prices vs. local wages
- **long difference IV regressions** of outcomes on market access, using straight lines between planned corridor
  hubs as an instrument (following Faber 2014)
- a **budget reallocation exercise** that picks which segments to pave to trace out the best tradeoff between
  growth and forest, then measures how far Kenya's actual roads fall from it

The full argument, equations, and identification discussion are in the [proposal](product/proposal.pdf).

<p align="center">
  <a href="product/proposal.pdf"><img src="product/images/proposal_page1.png" width="300" alt="First page of the proposal"></a>
  &nbsp;&nbsp;
  <a href="product/slides.pdf"><img src="product/images/slide_satellite.png" width="420" alt="Slide on checking OSM against satellite imagery"></a>
</p>

## Repository

```
code/       data download, market access, outcomes, satellite check, figures (python)
product/    proposal and slides (latex + pdf), figures, readme images
```

All data are free and openly licensed: OpenStreetMap (via ohsome), WorldPop, harmonized DMSP/VIIRS nightlights,
Hansen Global Forest Change, ESA CCI land cover, GHSL, GADM, and Landsat via Microsoft Planetary Computer. Raw data
is not tracked; the scripts download and rebuild it.

```bash
pip install -r code/requirements.txt
python code/01_get_data.py
python code/02_market_access.py        # about 50 min
python code/03_outcomes.py
python code/04_satellite_validation.py # about 10 min
python code/05_figures.py              # writes product/figures/
cd product && latexmk -pdf proposal.tex && latexmk -pdf slides.tex
```
