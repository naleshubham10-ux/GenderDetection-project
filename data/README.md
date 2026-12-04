# Dataset

Download the DataMites dataset and extract it into this folder:

https://d3ilbtxij3aepc.cloudfront.net/projects/AI-Capstone-Projects/PRAICP-1001-GenderDetc.zip

Any folder layout works, as long as images sit inside folders named `Male` / `Female`
(case-insensitive; `man`/`woman` also accepted). Example:

```
data/
└── PRAICP-1001-GenderDetc/
    ├── Male/   *.jpg
    └── Female/ *.jpg
```

If there is a `Test` / `Validation` folder it is used as the test set; otherwise an 80/20 stratified split is made.
Processed arrays are cached in `data/_cache/` (delete it to rebuild).
