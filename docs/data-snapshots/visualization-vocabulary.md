---
title: Visualization type vocabulary
sidebar_label: Visualization Vocabulary
description: How to choose among the 31 visualization type codes in Data Snapshot Metadata Schema v1.5.
---

# Visualization type vocabulary

## How to label a snapshot

In the Metadata Reviewer, open **Structure → Visualization types**. Each
entry has a **Normalized value** and **Source text**. You can fill either
or both.

1. **Look at how the data are shown.** Check whether values are conveyed by
   bar length, point position or size, color, arrows, or entries in rows
   and columns.
2. **Choose the most specific supported code from the tables below.**
   For an ordinary grouped or stacked bar chart, use `bar_chart`.
   For mirrored bars comparing the age distributions of two groups, use
   `population_pyramid`.
3. **Copy Source text when the snapshot names the form.** Keep the exact
   wording, for example `Bar Graph`, alongside the code `bar_chart`.
   A topic caption such as “Enrollment by district” leaves Source text blank.
4. **Handle unfamiliar forms.** If the form has a printed name and no
   supported code fits, enter Source text alone. If you have neither a
   supported code nor a printed type name, leave Visualization types
   empty. In JSON you can omit the field or set it to `null`.

### Snapshots with more than one form

- For a figure with separate panels, add `composite_figure` and the distinct
  types visible in its panels. Three line-chart panels need one
  `line_chart` code. Record panel headings in `panel_titles`.
- For a single plot that overlays bars and a line, use `bar_chart` and
  `line_chart`. If a shaded band around a line shows uncertainty, use
  `line_chart` and `error_band`.
- Use `dashboard` when the overall layout brings indicators together for
  monitoring. Use `infographic` when charts, illustrations, and text work
  together to explain a topic. Include identifiable component types.

This example represents a two-panel figure with a line chart and a flow map.
Neither panel has a printed name for its visualization type.

```json
{
  "visualization_types": [
    {"normalized_value": "composite_figure"},
    {"normalized_value": "line_chart"},
    {"normalized_value": "flow_map"}
  ]
}
```

### Common decisions

| What you see | What to enter |
| --- | --- |
| Bars compare named categories, such as districts or sectors. | Use `bar_chart`. Use `histogram` when the bars count or summarize observations in numeric bins, such as income ranges. |
| The values are read from printed table cells. Shading highlights a few entries. | Use `table`. Use `heatmap` when cell colors systematically encode the values across the grid, even if the cells also show numbers. |
| Each point's position on two quantitative axes gives its values. | Use `scatter_plot`. When marker size also shows a quantity, use `bubble_chart`. Use `dot_plot` for dots showing values along a common scale, often one row per category. |
| Colors differ by geographic area, or sized circles sit at specific locations. | Use `choropleth_map` for values shown by area fills and `symbol_map` for values shown by symbols. A caption that calls sized circles a “Heatmap” can supply Source text while the code follows the circles. |
| A continuous color surface shows concentrations across a map. | Use `map` in this schema version. Use `map` for a general reference map as well. |
| Arrows show movement between places, bands connect stages, or boxes lay out a workflow. | Use `flow_map` for the mapped movement, `sankey_diagram` when band width shows amounts flowing between nodes, and `flow_diagram` for workflow steps or transfers. |

## Charts and plots

| Code | When to use it |
| --- | --- |
| `bar_chart` | Bar lengths compare categories. Includes horizontal, vertical, grouped, stacked, and diverging layouts. |
| `line_chart` | Connected points show variation across ordered positions. |
| `area_chart` | A filled area beneath or between lines encodes values over an ordered scale. |
| `pie_chart` | Slices of a circle encode shares of a whole. |
| `donut_chart` | Slices of a ring encode shares of a whole. |
| `scatter_plot` | Position on two axes encodes paired quantitative values. |
| `bubble_chart` | Marker size encodes a quantity in addition to marker position or grouping. |
| `dot_plot` | Dots encode values on a common scale, often arranged in rows or stacks. |
| `histogram` | Bars show a distribution over bins of a quantitative variable. |
| `density_plot` | Curve height shows the estimated density of values along a numeric scale. |
| `heatmap` | Color encodes values across a grid or matrix. |
| `box_plot` | Boxes and whiskers summarize the distribution of values. |
| `violin_plot` | The width of a mirrored shape encodes estimated density. |
| `error_bar` | A line or whisker at an estimate shows its uncertainty or variability. |
| `error_band` | A shaded envelope around a series shows its uncertainty or variability. |
| `radar_chart` | Values for several variables are plotted along axes radiating from a common center. |
| `treemap` | Nested rectangles show a hierarchy and encode magnitude by area. |
| `population_pyramid` | Mirrored bars show age distributions for two population groups, usually by sex. |

## Maps

| Code | When to use it |
| --- | --- |
| `map` | General map, including administrative reference maps, when a more specific cartographic form is unsupported. |
| `choropleth_map` | Shading or patterns encode a variable across geographic areas. |
| `symbol_map` | Symbols placed at geographic locations encode data through their presence, size, shape, or color. |
| `flow_map` | Lines or arrows trace movement between geographic locations. |

## Tables

| Code | When to use it |
| --- | --- |
| `table` | Values or entries are organized in rows and columns. Includes statistical tables, cross-tabulations, and time-series tables. |

## Diagrams and frameworks

| Code | When to use it |
| --- | --- |
| `network_diagram` | Nodes and links depict relationships among entities. |
| `flow_diagram` | Paths or arrows depict transfers or sequences, including flowcharts, when a more specific flow type is unsupported. |
| `sankey_diagram` | Link widths encode amounts flowing between nodes. |
| `timeline` | Events or milestones are arranged along a time scale or in chronological order. |
| `diagram` | General schematic when a more specific form is unsupported. |

## Pictorial and composite forms

| Code | When to use it |
| --- | --- |
| `infographic` | The overall layout uses text and visuals together to explain data or findings. |
| `dashboard` | The overall layout groups indicators and views for monitoring. |
| `composite_figure` | Multiple distinct views or panels form one figure. |

## Review basis

[Schema v1.5](metadata-schema.md) retains all 28 v1.4 codes and adds
`population_pyramid`, `sankey_diagram`, and `flow_map`. The
[research vocabulary review](https://github.com/ajdajd/data-snapshot/blob/a2a63342e49003915fd0a3eeffaff8a6f23ac7f0/docs/schema_v1.5/visualization-vocabulary-review.md)
documents the evidence behind the additions and the proposal for `density_map`.
