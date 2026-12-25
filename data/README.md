# Data

`Used_Car_Prices.csv` has 8,128 rows, one per listing. 1,678 of them are repeats and are removed when the
data is loaded.

| Column | Meaning |
| --- | --- |
| `brand` | First word of the car name (32 brands). Longer names are cut, for example "Land" for Land Rover |
| `km_driven` | Kilometers driven |
| `fuel` | Diesel, Petrol, CNG or LPG |
| `owner` | First Owner, Second Owner, Third Owner, Fourth & Above Owner, or Test Drive Car |
| `selling_price` | Selling price. The file does not name the currency. The source, CarDekho, is an Indian website, so it is most likely Indian rupees |

## Source and licence

Taken from `Car details v3.csv` in the
[Vehicle dataset](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) (version 4) by
Nehal Birla and collaborators on Kaggle. Changes: `brand` was taken from the car name, and only the five
columns above were kept.

Kaggle lists the dataset under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/),
and its contents under the [Database Contents License](https://opendatacommons.org/licenses/dbcl/1-0/). This
copy stays under the same licences.
