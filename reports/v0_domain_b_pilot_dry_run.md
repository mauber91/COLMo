# COLMo v0 Domain B pilot

- Experiment: `v0-domain-b-pilot`
- Pilot size: 20
- Dry run: True
- Canary rate: 0.3

| System | mean F1 | cloud tokens | total cost USD | canary exposure |
|---|---:|---:|---:|---:|
| cloud-only | 0.000 | 1979 | 0.0105 | 0.450 |
| local-only | 0.000 | 0 | 0.0000 | 0.000 |
| naive-preprocess | 0.000 | 1948 | 0.0104 | 0.000 |
| cloud-mini-workers | 0.000 | 8107 | 0.0255 | 0.450 |
| minions-style | 0.000 | 5616 | 0.0248 | 0.000 |
| colmo-v0 | 0.000 | 15369 | 0.0645 | 0.450 |
| colmo-no-verifier | 0.000 | 5616 | 0.0248 | 0.000 |

## Full-run cost projection

- **cloud-only**: ~$0.08 total (cloud $0.08, 14842 cloud tokens at N=150)
- **local-only**: ~$0.00 total (cloud $0.00, 0 cloud tokens at N=150)
- **naive-preprocess**: ~$0.08 total (cloud $0.08, 14610 cloud tokens at N=150)
- **cloud-mini-workers**: ~$0.19 total (cloud $0.19, 60802 cloud tokens at N=150)
- **minions-style**: ~$0.19 total (cloud $0.19, 42120 cloud tokens at N=150)
- **colmo-v0**: ~$0.48 total (cloud $0.48, 115268 cloud tokens at N=150)
- **colmo-no-verifier**: ~$0.19 total (cloud $0.19, 42120 cloud tokens at N=150)
