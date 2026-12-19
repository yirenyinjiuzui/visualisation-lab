# Plot Atlas

**Would you assign a point to the same cluster by eye?** In a rerun of my seven-feature K-means example, **41 of 200 records** are closer to a different centre after projection onto two dimensions.

[Open the live demo](https://yirenyinjiuzui.github.io/visualisation-lab/) · [Explore the charts](#explore-the-charts) · [Check the projection](#check-the-projection) · [Rebuild the viewer](#rebuild-the-viewer)

![Plot Atlas showing four projected clusters with a seven-indicator profile for group D](preview.png)

## Explore the charts

The four interactive views are available in English and Chinese. For offline use, [download the ZIP](https://codeload.github.com/yirenyinjiuzui/visualisation-lab/zip/refs/heads/main), extract it and open `explore.html` in a browser.

| View | Try this | What to look for |
| --- | --- | --- |
| Clusters | Select **D**, then **Mark projected disagreements**. | 18 of 45 points have a different nearest centre on the page. Switch to the 3D view and rotate it. |
| Tree paths | Choose **80% / 25%**. | The first tree ends at Strict. The forest assigns Moderate to the same illustrative input. |
| Charts | Switch between the box and violin plots. | Compact and midsize vehicles both have a median of 27 highway mpg, but their observed maxima are 44 and 32 mpg. |
| Spectrum | Jump from **First peak** to **First empty**. | Layer 373 has 1,014 positive readings at 981 sites. Layer 2,536 has 1,054 numeric readings and none pass the positive filter. |

## Check the projection

I standardised seven indicators from a 200-row AI impact exercise, then fitted four K-means clusters in that space. The preprocessing code supports column-median imputation. All seven inputs were complete in this copy, so the rule filled **zero** values.

I projected the same points and the four fitted centres onto the first two principal components. Together they retain **34.19%** of the variance. For each point I compared its fitted group with the nearest projected centre by Euclidean distance, using unrounded coordinates and equal display scales.

| Group | Records | Nearest centre changed in 2D |
| --- | ---: | ---: |
| A | 48 | 11 |
| B | 47 | 5 |
| C | 60 | 7 |
| D | 45 | 18 |

The circles and connecting lines show where the projection changes that judgement. The original colours stay fixed. This count measures how the picture changes distances. There are no ground-truth classes in this clustering exercise.

The rotating view uses AI adoption, generated content volume and revenue gain. Each axis is divided into ten equal-width bins for display. The point lists in the two views are independently sorted and carry no row identifiers. Group profiles report means in standard deviations from the full sample.

## Read the other views

**Tree paths.** A separate classifier uses AI adoption and human–AI collaboration to predict a regulation label in the exercise data. The training split uses 80% of the records with seed 42. The forest contains ten trees with seed 0. The four example inputs were chosen for this viewer. Each recorded path follows the first fitted tree. The forest averages class probabilities before choosing a label. These examples illustrate decision rules and provide no evidence about real regulatory policy.

**Vehicle charts.** The highway plots use counts by vehicle class and mpg from the local ggplot2 mpg exercise (234 records). The box plots use linearly interpolated quartiles and 1.5 IQR whiskers. The violins use a Gaussian kernel with a bandwidth of 1.5 mpg and equal maximum widths. The separate correlation view uses six numeric columns from the mtcars exercise (32 cars). Select any cell for its Pearson coefficient.

**Frequency layers.** The original pandas and Folium workflow filtered for readings above zero. Of 1,021 distinct coordinate pairs, 999 had at least one positive reading. Repeated observations account for the gap between reading counts and site counts. The viewer arranges 2,816 layers in ascending frequency order, left to right, with 88 cells per row. It encodes counts, without revealing positions or measurements. Across all layers there are 2,102,280 positive readings and 117 empty frames. The slider uses ordinal indices because the acquisition code and the archived map used inconsistent unit labels.

## Rebuild the viewer

With Python 3.10+ and the standard library, run these commands in the extracted folder. Use a new output name for each build.

```sh
python -m unittest -v test_lab
python build.py --out local.html
```

[build.py](build.py) embeds [model summaries](models.json), [chart statistics](charts.json) and [layer counts](layers.csv) in [the viewer template](viewer.html). The checks cover the recorded assignments, tree branches, quartiles, correlations, layer totals, invalid inputs and byte-for-byte reconstruction.

### Optional analysis scripts

The viewer works from the published summaries. Refitting the models requires separate input data. Use a compatible local copy of the exercise tables or your own authorised data. The scripts write new summaries and leave the source files untouched. The viewer text and tests describe the original study.

- [models.py](models.py) lists the seven input column names in `FIELDS` and expects a `Regulation Status` of Lenient, Moderate or Strict. The two forest predictors must be complete. The replay used Python 3.13.5, NumPy 2.3.4 and scikit-learn 1.8.0.
- [summarise.py](summarise.py) reads the vehicle columns listed in the script and a wide measurement table. The first column is an observation field, followed by `latitude`, `longitude` and numeric frequency headers. It filters strictly positive readings and counts each site once per layer.

```sh
python -m pip install numpy==2.3.4 scikit-learn==1.8.0
python -m unittest -v test_models
python summarise.py ../mpg.csv ../cars.csv ../wide.csv --out private
python models.py ../indicators.csv --out private/models.json
```

## Project context

I worked on the Python analysis and visualisation side of a team-built Next.js platform. I wrote 19 plotting scripts using Matplotlib and Seaborn. The platform had 12 chart pages and 22 modelling examples across classification, clustering and regression.

I used Codex to prepare this portfolio edition, including the bilingual viewer, projection check and tests. It contains selected analyses from the platform. The original website, coursework submissions, source datasets, geographical coordinates and fitted models are excluded.
