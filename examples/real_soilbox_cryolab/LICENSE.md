# Cryolab Real Multi-View Soilbox Dataset (`Ex61`) — Attribution & License

- **Dataset**: *Photogrammetric data of cryolab experiments, part 1* (`Ex61: HQ_M3.7_To-0.1_Ta1.1_Tw4.4`)
- **Authors**: Eliisa Lotsari, Marijke de Vet, Dan Parsons, Stuart McLelland, Brendan Murphy (University of Hull, UK)
- **Publication**: *Water Resources Research* (AGU)
- **Repository / DOI**: <https://doi.org/10.5281/zenodo.13364645>
- **License**: **Creative Commons Attribution 4.0 International (CC BY 4.0)** — <https://creativecommons.org/licenses/by/4.0/>

## Subset Included Here

- `T0_0h/`: Real multi-view Canon EOS 600D photos before channel erosion (resized to 1280×853 clean-EXIF JPEG from `Canon_experiment61_before_photos`).
- `T1_0.55h/`: Real multi-view Canon EOS 600D photos after 32 min 56 sec of bank erosion (`0.55 h`, resized to 1280×853 clean-EXIF JPEG from `Canon_experiment61_after_photos`).
- `layout.json`: Verbatim physical 3D local coordinates (m) of the 6 rigid Agisoft Metashape circular coded targets from `WRR_Lotsari_et_al_Local_coordinates_Metashape_markers_cryolab.csv`.
- **Published Reference Benchmark** (Appendix Table 2, `WRR_Lotsari_et_al_Metadata_of_cryolab_experiments.docx`):
  - Duration: `32 min 56 sec` (`0.55 h`), no undercutting
  - Published Metashape SfM volumetric erosion (239 before + 210 after full-res photos): **356 cm³ (0.356 L)**
  - Published Metashape control-point georeferencing RMSE: `1.51 mm` (before) / `1.46 mm` (after)
