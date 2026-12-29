# Fault screening for indoor temperature sensors

I added a 3 °C step to a recorded kitchen temperature trace. Screening inconsistent readings reduced Kalman filter RMSE from 1.337 to 0.443 °C. With a healthy sensor, the same rule raised RMSE from 0.098 to 0.190 °C.

[Filter](study.py) · [Errors by fault and threshold](results/error.csv) · [Example trace](results/example.csv)

![An injected six-day drift in one trial and average reconstruction error over the entire four-week test period.](results/figure.svg)

*An injected six-day drift in one trial and average reconstruction error over the entire four-week test period.*

## Measured temperatures  ·  Injected sensor faults

The first 2,617 hours fit a linear kitchen-temperature estimate from living-room and bathroom readings. A scalar random-walk filter combines this estimate with the kitchen channel. On the final 672 hours, 20 seeds vary the onset of each six-day fault and the added measurement noise.

| Condition | Hold last | Kalman | Gate 2.5 |
|:---|---:|---:|---:|
| No fault | 0.119 °C | 0.098 °C | 0.190 °C |
| Gradual drift | 0.812 °C | 0.779 °C | 0.488 °C |
| Sudden step | 1.395 °C | 1.337 °C | 0.443 °C |
| Shared bias | 1.395 °C | 1.390 °C | 1.403 °C |

## Agreement can conceal a shared fault

When all three channels shift by 3 °C, the auxiliary estimate moves with the kitchen sensor. A disagreement test then has little evidence of a problem. The reference is the original kitchen trace, so these errors measure recovery of a recorded signal rather than absolute thermometer accuracy.

The filter first updates with the auxiliary estimate. It skips the kitchen update for missing or repeatedly identical readings, or when disagreement exceeds a multiple of the combined standard deviation. Process variance comes from first differences in the training period. The auxiliary and kitchen errors are treated as independent, a simplification in a building with shared disturbances.

The [trial log](results/runs.csv) separates fault-window error from whole-period error, recall and false alarms. [Threshold sensitivity](results/error.csv) compares multipliers 2, 2.5 and 3, including frozen readings and dropout. A value of 2.5 illustrates a compromise. In the dropout case, ordinary Kalman filtering has lower error.

## Meter data and reuse

Luis Candanedo (2017), [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G), UCI Machine Learning Repository. The derived observations are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Hourly means of T1, T2 and T5, rounded to 0.001 °C. Rows preserve the original order. The simulated faults are introduced at runtime. Only complete groups of six consecutive ten-minute readings are retained. The 3,289 hours span 11 January to 27 May 2016. To rebuild the included data, download the [original file](https://github.com/LuisM78/Appliances-energy-prediction-data/blob/master/energydata_complete.csv) and run `python prepare.py energydata_complete.csv` before the study.

## Reproduce the results

Run from the repository root in a fresh Python 3.12 environment. The bundled inputs and fixed random seeds allow offline execution after installation.

```bash
python -m pip install -r requirements.txt
python study.py
python -m unittest -v
```

The scripts overwrite the generated files in [results](results/). Set `PRINT_FIGURES` to an existing directory to export additional PDF and PNG copies.
