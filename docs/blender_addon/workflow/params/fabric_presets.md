# 🧵 Fabric Presets

**Preset** offers six fabrics on **Shell** groups and five soft solids on **Solid** groups. Other types have none.

## Applying a Preset

Pick one from **Preset** in **Material Params**, above the profile row. It applies at once, and the dropdown returns to **Select Preset...**.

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
| **Leather** | 13000                  | 0.4             | 1.8            | 0.50     | 2                |

- **Silk** and **Flag** are very drapey, with low friction. **Flag** models a synthetic banner cloth.
- **Cotton** and **Wool** are medium.
- **Denim** drapes least.
- **Leather** barely stretches, but droops more than Cotton or Wool.

Moduli are calibrated membrane stiffnesses, not textbook values in Pa. While **Density-Normalized (Pa/ρ)** is on, **Density** changes inertia and contact, not the draped shape.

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

The report shows each fabric's **drape**, **cantilever bend** and **stretch**. Silk and Wool stretch more easily than Denim and Leather.

:::{raw} html
<p><a class="reference external" href="../../../fabric-report/index.html"><strong>Open the fabric calibration report &raquo;</strong></a></p>
:::

:::{note}
Drape follows the Cusick method; bending follows ASTM D1388.
:::
