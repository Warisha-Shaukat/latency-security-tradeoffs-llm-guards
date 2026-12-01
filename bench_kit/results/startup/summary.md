| image | guard | runs | start-to-healthy s, mean (min-max) | idle mem MB, mean (min-max) | image size MB |
|---|---|---|---|---|---|
| ragbench:latest | ragdefender | 5 | 4.12 (3.96-4.36) | 357.1 (356.6-357.6) | 2163 |
| ragbench:latest | none | 5 | 0.44 (0.41-0.46) | 35.7 (35.3-36.2) | 2163 |
| ragbench-light:latest | none | 5 | 0.48 (0.41-0.69) | 36.6 (34.8-41.3) | 246 |

Image size = `docker image inspect --format {{.Size}}` (bytes / 1e6).
