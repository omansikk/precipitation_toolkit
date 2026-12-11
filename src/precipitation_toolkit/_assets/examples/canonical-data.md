# Canonical data format, schema 1.0

A dataset is a directory of UTF-8 CSV files with a schema_version.txt file, or an XLSX workbook with the equivalent named tabs and a version row on Instructions. Use the template headers in their original order. Use literal text cells for tokens with trailing zeros, leading zeros or precision beyond Excel's numeric storage. The package stores each value as text. Optional tables may be omitted. Empty cells serialize as empty strings. Omit a channel entirely if no record exists. Use an explicit missing row when the measurement slot itself matters.

| Table | Required per row | Other fields and interpretation |
|---|---|---|
| sources | id, file, sha256, description | The digest covers original file bytes. File is the source filename or recorded relative location. The custody directory stores originals at digest/filename. |
| runs | id, experiment_id | group_id groups conditions. batch_id identifies the physical charge. recipe_id identifies a recipe revision. repeat_type is independent, technical, unknown or none. Known independent/technical runs require batch_id. reactor and regime are declared terms. clock_origin defines time zero. Ni/Mn/Co fractions are elemental mole shares. seed_mass_kg is initial dry solid mass. seed_psd_id references a PSD measurement record. |
| initial | id, run_id | Ni/Mn/Co/Na/sulfate/ammonia_N fields are extensive formal dissolved amounts in mol. liquid_m3 and suspension_m3 are distinct inventories. solvent_kg is solvent mass, excluding solutes. |
| segments | id, run_id | start_hex and stop_hex are exact seconds. Formal feed component rates are mol/s, liquid_m3_s is m³/s and solvent_kg_s is kg/s. pH is dimensionless, temperature_K is absolute, overflow_m3_s is suspension overflow rate. Attach stock compositions and per-stream rates and conversions in the source files referenced by locator. Native uses rates summed on the declared input basis. |
| events | id, run_id, sample_id, phase | time_hex, time_uncertainty_s in seconds, phase order, draw_m3 for discrete slurry withdrawals only. Blank or uncertain time can be retained for descriptive use. Phases and exact ordering are in the schedule contract. |
| measurements | id, event_id, channel, censor, repeat_type | value, unit, basis, loq and uncertainty on the reported scale. Instrument identifies the device/export. Method identifies the analytical interpretation. repeat_group links repeated determinations. dependence is iid, dependent, unknown or blank. Record preparation, filtration, measurement temperature_K, dispersion, optics, workup, conversion and raw cell/row metadata. |
| psd | id, measurement_id, left, right, value | References an observed PSD measurement. Edge units, weighting and representation are on that parent. Bin order is file order. Each row has its own source locator. |

source_id, locator and role apply to every non-source table. Declare forcing, assumption or measurement. Missing source metadata generates a provenance warning. Native forcing requires lineage. An instrument read-back and a setpoint can coexist on separate rows. An inferred constant feed or planning draw uses assumption lineage with its evidence. Original source values remain available even when a value has been converted. Record formula, factor, denominator and reason in conversion or in a digest-linked source. Files and rows with confidential content stay in local custody.

## Measurement channels

| Channel | Supported unit/basis checks | Meaning |
|---|---|---|
| D43, D32, DV10, DV50, DV90 | m, mm, um, nm. Declare size convention and basis. | Size summaries are separate channels. DV quantiles are volume quantiles. State interpolation convention in method. |
| GSD, span | Unit 1. Declare weighting/convention. | GSD is an exponential log-width under the declared convention. Span is a separate reported measure. |
| PSD | Edge units m, mm, um, nm. Basis number, volume or mass. | Method fraction, percent, density_d, density_ln_d, density_log10_d, or cdf. Values are bin masses, percent bin masses, densities in the declared coordinate, or successive right-edge cumulative fractions. |
| Ni, Mn, Co | Liquid basis for mol/m3, mol/L, mg/L or g/L. Solvent basis for mol/kg. | Filtered elemental total requires filtration conditions and workup. Values may be retained when metadata is incomplete. Model matching then needs review. |
| ammonia_N | Same concentration choices, with mass expressed as N. | Method operational_total or operational_free. Retain assay definition, preparation and measurement temperature. |
| solid_mass, recovered_dry_mass | g or kg. Basis dry or wet, with recovered dry mass explicitly dry. | State vessel inventory versus sampled/recovered material and workup. |
| dry_solid_loading, wet_solid_loading, solid_loading | kg/m3 or g/L. Basis slurry or liquid. | State workup, dry/wet basis and denominator. Prefer the explicit dry/wet channel names. |
| solid_composition | Unit 1, dry_mass_fraction or dry_mole_fraction. | State the constituent in method and retain digestion/procedure. |
| pH, SEM | pH unit 1. SEM m, um, nm or 1. | SEM morphology is optional descriptive metadata. State the statistic and measurement protocol. |

The conversion function multiplies liquid mol/L by 1000 to yield mol/m³. Element mg/L numerically equals g/m³ and divides by atomic mass in g/mol. Mass concentration for ammonia_N uses N atomic mass. Mol/kg solvent remains molality unless both solvent mass and liquid volume are supplied for the same sample. Then multiply by kg solvent/m³ liquid. Solid g/L and kg/m³ have equal numerical values on the same slurry or liquid basis.

Censor codes are observed, below_loq, above_loq or missing. Censored records carry the applicable positive limit and a blank value. An observed numeric zero is stored as zero. Group genuine technical repeats under a stable repeat_group and retain each read. A single observed record can still have unknown or dependent error. An uncertainty field preserves a reported magnitude. Document its meaning, such as standard deviation, coverage interval half-width, or digitization resolution, with the original source. Leave unknown measurement temperatures blank.

PSD validation integrates densities as height times bin width in the declared coordinate, and converts CDFs by adjacent differences. Edges must be positive, ascending and nonoverlapping. CDF edges must be contiguous and cumulative mass monotonic. The absolute normalization tolerance is 1e-6 in fraction units. There is no renormalization. A scalar quantile bin-support check requires explicit same_curve_inverse_cdf and shared event, instrument, optics, dispersion and volume basis. Bin masses do not determine exact scalar moments within bins. Normalized PSD alone carries no absolute solid mass or particle-count scale.

## Record identity

Use one stable id per row within its table. Keep exact case and punctuation. Model joins use (run_id, sample_id, time_hex, phase) plus channel, with separate IDs for individual measurements and bins. The phase rank distinguishes explicitly coincident records. Use precipitation clock SECONDS for known new clocks. Copy an existing archived binary64 hex string verbatim. Convert clocks from source units once and record the time origin and conversion. Neighboring representable timestamps remain distinct.
