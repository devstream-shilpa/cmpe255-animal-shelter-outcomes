# Who Gets a Second Chance? Outcomes at the Long Beach Animal Shelter, 2017-2024

CMPE 255 (Data Mining) course project, San Jose State University.
Author: Shilpa Suresh Kumar

## Dataset

`data/longbeach.csv` contains 29,787 intake and outcome records from Long Beach Animal Care Services
(Long Beach, California), covering January 2017 to December 2024, with 22 columns.

**Source:** City of Long Beach open data portal, *Animal Shelter Intakes and Outcomes*:
https://data.longbeach.gov/explore/assets/animal-shelter-intakes-and-outcomes/view/

The city's dataset is updated continuously. This file is a fixed snapshot (records through December 2024),
as archived by the TidyTuesday project in March 2025
(https://github.com/rfordatascience/tidytuesday/tree/main/data/2025/2025-03-04),
so that the analysis results stay reproducible.

## Loading the data

```python
import pandas as pd
url = 'https://raw.githubusercontent.com/devstream-shilpa/cmpe255-animal-shelter-outcomes/main/data/longbeach.csv'
df = pd.read_csv(url)
```
