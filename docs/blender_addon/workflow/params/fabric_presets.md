# 🧵 Fabric Presets

**Preset** offers nine fabrics on **Shell** groups and five soft solids on **Solid** groups. Other types have none.

## Applying a Preset

Pick one from **Preset** in **Material Params**, above the profile row. It applies at once. The dropdown shows the preset the group has, and **Custom** once a value differs. The **Tailor** panel has the same dropdown.

<!-- [feature] prop:ObjectGroup.young_mod_density_normalized -->
A preset sets only the rows in the tables below and turns on **Density-Normalized (Pa/ρ)**. It never changes **Type**. [Padlocked](material.md#padlocks) rows keep their value.

The MCP tools `list_material_presets` and `apply_material_preset` do the same; see [MCP Scene Setup](../../integrations/mcp_scene_setup.md). A preset for another **Type** is refused. The result lists applied rows under `written` and padlocked rows under `kept_locked`.

## Shell Presets

<!-- [feature] prop:ObjectGroup.solid_model --> <!-- [feature] prop:ObjectGroup.shell_model --> <!-- [feature] prop:ObjectGroup.rod_model --> <!-- [feature] prop:ObjectGroup.enable_strain_limit -->
Every fabric sets **Model** to **Baraff-Witkin**, **Density** to 1.0 kg/m², **Enable Strain Limit** on, and:

| Preset      | Young's Modulus (Pa/ρ) | Poisson's Ratio | Bend Stiffness | Friction | Strain Limit (%) |
| ----------- | ---------------------- | --------------- | -------------- | -------- | ---------------- |
| **Silk**    | 500                    | 0.4             | 1.42           | 0.25     | 6                |
| **Flag**    | 1000                   | 0.4             | 0.83           | 0.30     | 4                |
| **Cotton**  | 5500                   | 0.35            | 4.3            | 0.35     | 5                |
| **Wool**    | 2000                   | 0.4             | 3.67           | 0.40     | 8                |
| **Denim**   | 10000                  | 0.25            | 10.0           | 0.50     | 3                |
| **Soft Crepe** | 1500                | 0.35            | 2.0            | 0.35     | 5                |
| **Leather** | 13000                  | 0.4             | 1.8            | 0.50     | 2                |
| **Wool Suiting** | 5000              | 0.4             | 4.6            | 0.40     | 5                |
| **Cotton Poplin** | 5000             | 0.4             | 6.2            | 0.35     | 5                |

### How the Fabrics Differ

| Presets | Character |
| ------- | --------- |
| **Silk**, **Flag** | Very drapey, with low friction. **Flag** models a synthetic banner cloth. |
| **Cotton**, **Wool** | Medium. |
| **Denim** | Drapes least. |
| **Soft Crepe** | For full skirts in motion. |
| **Leather** | Barely stretches, but droops more than Cotton or Wool. |
| **Wool Suiting**, **Cotton Poplin** | For tailored clothes. They drape like **Wool** and **Cotton** but shear as woven cloth does. |

### Woven Shear, Folds and Bend Friction

Three presets turn **Woven Shear** on. Every mesh in their group needs a flat pattern in its UV map.

| Preset | **Shear Ratio** | **Shear Limit** (degrees) |
| ------ | --------------- | ------------------------- |
| **Soft Crepe** | 0.02 | 40 |
| **Wool Suiting**, **Cotton Poplin** | 0.05 | 35 |

The other fabrics turn **Woven Shear** off. No fabric turns **Keeps Folds** on or sets **Bend Friction** above 0.

**Soft Crepe** was set by eye on a walking circle skirt with a **Step Size** of 0.002 s, not by a drape test.

For **Wool Suiting** and **Cotton Poplin**:

- **Keeps Folds** is off, because it softens cloth where it lies over an edge and these fabrics would then drape less stiffly than stated.
- For creases that stay, turn it on and set **Fold Radius** to 0.015 for the suiting or 0.017 for the poplin. Lower **Fold Share** as well: the cloth then hangs almost as stated.
- **Bend Friction** is 0. It stiffens the drape too. At 20 the suiting goes from 62 % to 68 %. The poplin goes from 69 % to 78 %. Lower **Bend Stiffness** with it.
- The two fold radii are estimates, tried on a test sleeve. The suiting's was also tried on one A-line skirt, standing and in a knee bend. Neither was tried in a walk.

A preset applied in an earlier scene keeps its old values until it is applied again.

### Moduli, Density and Shrink

Moduli are calibrated membrane stiffnesses, not textbook values in Pa. While **Density-Normalized (Pa/ρ)** is on, **Density** changes inertia, contact and how much air slows the cloth, not the draped shape.

A density of 1.0 kg/m² is heavier than most real cloth, so air hardly slows it. For cloth in fast motion, set its real weight and raise [Air Density](scene.md#air-friction) as well.

<!-- [feature] prop:ObjectGroup.shrink_x --> <!-- [feature] prop:ObjectGroup.shrink_y -->
A **Shrink X** or **Shrink Y** other than `1` disables the preset's strain limit. The panel shows *Shrink/extend disables strain limiting*.

## Solid Presets

Every solid sets **Model** to **ARAP**, **Density** to 100 kg/m³, **Density-Normalized (Pa/ρ)** on, and:

| Preset                                  | Young's Modulus (Pa/ρ) | Real Young's modulus | Poisson's Ratio | Friction |
| --------------------------------------- | ---------------------- | -------------------- | --------------- | -------- |
| **Rubber** (vulcanized rubber)          | 2727.3                 | about 3 MPa          | 0.49            | 0.85     |
| **Silicone** (silicone elastomer, PDMS) | 1941.7                 | about 2 MPa          | 0.49            | 0.45     |
| **Foam** (flexible polyurethane foam)   | 1111.1                 | about 50 kPa         | 0.30            | 0.50     |
| **Sponge** (dry cellulose sponge)       | 3000.0                 | about 0.3 MPa        | 0.20            | 0.50     |
| **Jelly** (gelatin or ballistic gel)    | 144.2                  | about 150 kPa        | 0.49            | 0.10     |

These are not calibrated by simulation: each is the real modulus divided by real density. While **Density-Normalized (Pa/ρ)** is on, **Density** changes inertia and contact, not the static shape.

## Calibration Report

The report covers every fabric but **Soft Crepe**, **Wool Suiting** and **Cotton Poplin**, and shows its **drape**, **cantilever bend** and **stretch**. Silk and Wool stretch more easily than Denim and Leather.

:::{raw} html
<p><a class="reference external" href="../../../fabric-report/index.html"><strong>Open the fabric calibration report &raquo;</strong></a></p>
:::

:::{note}
Drape follows the Cusick method; bending follows ASTM D1388.
:::
