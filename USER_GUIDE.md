# 🏠 Real Estate Intelligence — User Guide

A screenshot-led tour of the map, house views, and chat workflows. For the project
overview and complete technical and setup documentation, see the [README](README.md).

> **About the screenshots in this guide.** These were captured from the local application
> and database on September 27, 2026 (with transit routing and layers, and the thinking-process panel, added in November 2026).
> At capture time the database contained 1,778 houses, 85,154 NRI records, 450 bike routes,
> ~5.9 M ZHVI rows, ~80 K Market Heat Index rows, and 76,000+ National Transit Map routes.
> Your screens will vary with the data loaded in your own database. Some views below
> reflect data or services that were unavailable in this local run; those states are called
> out where they appear.

---

## Contents

1. [Before you start](#before-you-start)
2. [The map](#the-map)
3. [The house sidebar](#the-house-sidebar)
4. [House Chat](#house-chat)
5. [General Chat](#general-chat)
6. [Thinking process](#thinking-process)
7. [Preferences](#preferences)
8. [Map layers](#map-layers)
9. [Bike route planner](#bike-route-planner)
10. [Transit routes & route planner](#transit-routes--route-planner)
11. [Commute times](#commute-times)
12. [The Data page](#the-data-page)
13. [Keeping data fresh](#keeping-data-fresh)
14. [Troubleshooting](#troubleshooting)
15. [Privacy](#privacy)

---

## Before you start

Follow the README for [prerequisites](README.md#prerequisites), [quick start](README.md#quick-start),
and [data sources](README.md#data-sources), including where files go and which datasets are
optional. At minimum, load a Redfin favorites export to see houses on the map.

---

## The map

The map opens centered on the US with your houses clustered by location. Zoom in and
clusters break apart into individual pins.

![Local map overview with clustered houses, the Map Layers panel, and the bike route planner](screenshots/01-map-overview.png)

- **Cluster badges** show how many houses are nearby — click one to zoom in.
- **♡ / heart-shaped markers** are houses you've favorited (toggle from the sidebar).
- For marker colors and the other basic map controls, see the README's [Usage Guide](README.md#usage-guide).

Zoomed into a city, individual houses are easy to pick out — including the mix of
favorited (heart) and non-favorited (plain pin) markers:

![House markers and clusters on the Pittsburgh map](screenshots/02-pittsburgh-houses.png)

The **🚲 Find a bikeable route** box in the top-left and the **Map Layers** panel in the
top-right are both always available. See the README for [bike routing](README.md#bike-routing)
and [map layers](README.md#map-layers).

---

## The house sidebar

Click a marker (or the **📋 House Details** button) to open the sidebar. It has six tabs:
**Details, Risk, Commute, Chat, Docs**, and **General**.

### Details

See the README's [Usage Guide](README.md#usage-guide) for the sidebar contents.

![Details for a Pittsburgh property, including its price, walk and bike scores, NRI summary, and history](screenshots/03-house-details.png)

### Risk

The screenshot shows the risk view; the README's [Usage Guide](README.md#usage-guide)
summarizes the risk fields.

![Risk tab: composite score and a ranked bar chart of every FEMA hazard](screenshots/04-house-risk-tab.png)

### Commute

See the README's [Commute times](README.md#commute-times) section for setup and behavior.

![Commute tab for the selected Pittsburgh property while local commute settings load](screenshots/05-house-commute-tab.png)

In this local run, the commute configuration endpoint returned an HTTP 500 error, so
the tab remained in its loading state rather than showing estimates.

### Docs

See the README's [Usage Guide](README.md#usage-guide) for the Docs tab contents.

![Docs tab showing that this property has no saved description or uploaded photos](screenshots/06-house-docs-tab.png)

### Chat & General

The README's [Usage Guide](README.md#usage-guide) summarizes the sidebar tabs and both chat
workflows. The screenshots below show them in context.

---

## House Chat

Ask this house's assistant about price, risk, or anything you've pasted in. It has
access to this specific property's data (and any comps in the same city) — it does
not compare across the whole map like General Chat does.

![House Chat answering a FEMA risk question for the selected Pittsburgh property](screenshots/07-house-chat.png)

For example questions and details about what House Chat can query, see the README's
[Usage Guide](README.md#usage-guide) and [capability matrix](README.md#capability-matrix).

---

## General Chat

Open with the **💬 General Chat** button in the top bar, or the **General** tab inside
any house's sidebar. This assistant can reason across *every* house, city, and dataset
you've loaded — not just the one you have open.

![General Chat identifying Raleigh as the city with the most houses in the loaded data](screenshots/08-general-chat.png)

For example questions and supported query areas, see the README's [Usage Guide](README.md#usage-guide)
and [capability matrix](README.md#capability-matrix).

---

## Thinking process

Both chats can show their working. The **🧠 Thinking** button in the top bar opens the **Thinking Process**
panel; sending a message in General Chat or House Chat opens it for you and it updates while the agent runs.

![The Thinking Process side panel showing every step of a General Chat run completed, beside the answer and its table](screenshots/15-llm-thinking-progress.png)

- Each agent shows the steps it will actually run, so the list is different per chat:
  **Query Planning → Data Model Retrieval → Code Generation → Code Execution → Answer Synthesis** in
  General Chat, and **Property Analysis → Code Generation → Code Execution → Answer Synthesis** in House Chat.
- The list advances as the turn advances: `●` is the step running now, `✓` a step that finished, `o` a step
  still to come, and `✗` a step that failed.
- It begins at **● Starting**, turns that into **✓ Started** once the first real step begins, and ends on
  **✓ result**. The finished list stays on screen until you send your next question.
- The answer itself appears in the chat as usual; a **Thinking process** link under any answer reopens the panel.
- If a step fails, it is marked `✗` and the badge reads **Failed** instead of **Completed**.

---

## Preferences

The **✨ Preferences** button in the top bar opens a review panel for what the assistant has learned
from your searches, your shortlist and the data layers you use. Nothing is applied automatically: the
panel shows the evidence, and only **Confirm** makes a preference durable.

The panel has five tabs:

- **Suggested** — filters, themes and layers that recur across your searches. Each card says how many
  times it was seen, across how many sessions, and why it was suggested. Use **Confirm** to keep it or
  **Not now** to silence it for a cooling-off period.
- **Confirmed** — your durable decisions. **Reset** removes one and lets the evidence speak again.
- **Shortlist** — patterns across the homes you hearted. This needs at least two saved homes.
- **Profile** — explicit facts such as your work location; they transfer between searches but are not
  inferred from what you type.
- **Dismissed** — suggestions in their cooling-off period, with **Try again**.

**Forget all** clears learned signals, preferences and profile facts. Your saved homes stay on the map;
the shortlist is rebuilt from those hearts, so the panel and the map stay consistent.

Confirmed preferences can make both chats more relevant: they appear as precedence-aware context, and a
confirmed city or ZIP can fill an *unstated* area on an individual-house ranking question. A place or
constraint you name in the current question always wins. The README's [Preferences](README.md#preferences)
section covers the full behavior and settings, and the Agent Architecture's
[section 14](AGENT_ARCHITECTURE.md#14-preferences-review-first-personalization) covers the implementation.

---

## Map layers

The **Map Layers** panel (top-right) controls what's drawn on the map. For the available
layers, combination rules, and how approved datasets appear automatically, see the README's
[Map layers](README.md#map-layers) section.

![Map Layers panel showing that NRI and population map fills are unavailable without cached tract geometry](screenshots/09-nri-risk-choropleth.png)

![Crime heatmap animation across Pittsburgh's available data years, with a constant density scale](screenshots/10-crime-heatmap.gif)

### Crime heatmap & year-by-year animation

When the **Crime** layer is turned on, the panel exposes historical filtering controls directly
inferred from the local crime database:

- **Year dropdown**: Displays all distinct years present in the dataset alongside an **"All years"** default.
  Selecting a single year scopes the heatmap aggregation strictly to incidents from that year, updating
  the map cells and the legend title (e.g. `Crime density (2020)`).
- **▶ Animate button**: Automatically steps forward through all available years at 1 frame per second.
  - **Constant density legend**: While animating, the color density gradient scale is locked across
    all years using the peak single-year density within the active viewport (`— scale locked` indicator).
    This ensures that red, orange, and blue intensities represent the exact same absolute incident
    densities from year to year, making multi-year trends and hotspots directly comparable without visual distortion.
  - **Interactive controls**: The year dropdown advances in sync with each frame. Clicking **⏹ Stop**,
    selecting any year manually from the dropdown, or unchecking the layer immediately halts the animation
    and returns the scale to standard mode.

![Bike Routes overlay: several colored facility-type lines with a legend](screenshots/11-bike-routes-layer.png)

The panel also includes **Transit Routes**, which draws nationwide transit routes (76,000+ features from the National Transit Map) as distinct blue lines (`#2563eb`) with route name and agency tooltips.

To add a dataset that can appear as a layer, see [The Data page](#the-data-page) and the README's
[Map layers](README.md#map-layers) documentation.

---

## Bike route planner

The control in the map's top-left finds a route on the locally ingested bike network.
See the README's [Bike routing](README.md#bike-routing) section for supported endpoints,
route behavior, and the services involved.

![A found bike route from Mount Washington to Point State Park, with facility overlap and stats](screenshots/12-bike-route-planner.png)

The result panel shows distance, estimated time, and the route's overlap with mapped bike
facilities.

---

## Transit routes & route planner

The National Transit Map nationwide route network and multimodal transit routing engine allow you to explore public transit routes on the map and plan point-to-point transit journeys directly within **General Chat**.

![Transit routes overlay on the Pittsburgh map and multimodal transit route directions with line badges in General Chat](screenshots/14-transit-routes-and-routing.png)

### Transit Routes map layer

- Open the **Map Layers** panel in the top-right.
- Under **Overlays**, check **Transit Routes**.
- The map renders transit routes as crisp blue lines (`#2563eb`) with tooltips displaying the transit agency, route short name, and route description.
- The layer dynamically queries 76,000+ routes in DuckDB scoped to your active map viewport with automatic deduplication.

### Transit routing in General Chat

- Open **General Chat** (💬 in the top navigation bar) and ask for transit directions between any two addresses, neighborhoods, or landmarks:
  - *"Find a transit route from Shadyside to Highland Park"*
  - *"How can I get from Downtown to Oakland using public transit?"*
  - *"Plan a transit route from Squirrel Hill to East Liberty"*
- The transit routing engine:
  1. Geocodes start and end locations using Nominatim (cached locally in DuckDB).
  2. Snaps both points to the nearest active transit lines within the National Transit Map network.
  3. Builds a local multi-line transit graph with spatial transfer intersections (within a 150-meter walking transfer buffer).
  4. Runs Dijkstra shortest-path search across route segments and transfer nodes.
  5. Computes realistic boarding instructions, line transfers, alighting stops, and travel times.
- **Interactive Route Card**: The chat response renders an embedded **Transit Route** artifact featuring:
  - Distinct transit line badges (e.g. `[64]`, `[71B]`, `[P1]`)
  - Origin, destination, distance in miles, and estimated trip time
  - Step-by-step transit maneuvers (Boarding, Transferring, Alighting)
  - An embedded interactive Leaflet map tracing the exact route geometry and transit stop markers

### Transit ridership & safety analytics

Beyond routing, General Chat can query national and agency-level ridership and safety records from the Federal Transit Administration (FTA) time-series datasets:
- *"Which transit agency had the highest ridership in 2025?"*
- *"Show me safety incidents and derailments for Pittsburgh Regional Transit over time."*
- *"Compare monthly ridership trends between Boston MBTA and Chicago CTA."*

The Data model includes `transit_route_zctas` and `transit_route_places`, which measure where route linework enters Census ZCTAs or Places. They support questions such as *"How many transit routes serve ZIP 15213?"* and *"How many route-miles of transit are inside Pittsburgh city limits?"*; the map still draws `transit_routes` as its line overlay, and the bridges are analytical tables rather than map layers.

These bridges do not create route-level ridership or safety: FTA reports those by agency, mode, service type and month/year. Place coverage follows the installed Census Place layer; generalized cartographic boundaries can shift overlap lengths, and agency `hq_city` is a headquarters location, not a service area. Route-only counts remain valid even when a National Transit Map NTD ID has no matching agency record.

---

## Commute times

Commute setup, estimates, supported modes, privacy implications, and self-hosting
instructions are documented in the README's [Commute times](README.md#commute-times) section.

---

## The Data page

Click **🗂️ Data model** in the top bar to see the catalog and add datasets. The README's
[Data page](README.md#the-data-page) section documents the catalog, upload and approval workflow,
and what the chats gain from approved datasets.

![The Data page: an auto-generated schema diagram grouped by domain, with relationships between tables](screenshots/13-data-catalog.png)

The page also lets you upload a dataset, review proposed links, and approve it. See the
README's [Adding New Data Sets](README.md#adding-new-data-sets) section for the ingestion paths.

---

## Keeping data fresh

After adding new files, reload just what changed:

```bash
python setup_data.py --only redfin    # just Redfin
python setup_data.py --only sold      # just sold homes
python setup_data.py --only crime     # just crime data
python setup_data.py --only bike      # just BikePGH route data
python setup_data.py --only transit   # FTA ridership, safety, and transit routes
python setup_data.py --only census    # CBSA crosswalk + tract/MSA populations
python setup_data.py --only zhvi      # just Zillow Home Value Index
python setup_data.py --only market_heat_index  # just Zillow Market Heat Index
python setup_data.py --only geocode   # retry pending sold-home geocodes
python setup_data.py --only match     # link sold records to houses
python setup_data.py --resolve-tracts # resolve missing house tract FIPS values
python setup_data.py                  # everything
```

The vector database also grows on its own — every description you paste into House Chat
is saved automatically.

---

## Troubleshooting

| Issue | Fix |
|---|---|
For setup and data-loading issues, see the README's [Troubleshooting](README.md#troubleshooting)
table. The README also documents [data sources](README.md#data-sources), [bike routing](README.md#bike-routing), and [transit routing](README.md#transit-routing).

---

## Privacy

- The README documents network use for [bike routing](README.md#bike-routing),
  [transit routing](README.md#transit-routing), and [commute times](README.md#commute-times).
- **Commute times** use public routing servers by default. See the README's [Commute times](README.md#commute-times)
  section for the exact data sent and self-hosting instructions.
- **Routing endpoints**: Bike and transit routing use Nominatim for geocoding input place names (cached locally in DuckDB). The route graphs and calculations themselves run entirely on your local machine using local DuckDB tables.
- **Preferences** are learned and stored locally in DuckDB. The evidence stores typed query-plan facts and UI actions, not raw question text. **Forget all** removes it; `PREFERENCES_CAPTURE_ENABLED=false` stops new learning.
- Everything else — your houses, descriptions, photos, risk data, and chat history —
  stays in the local DuckDB/Chroma files under `data/`.
