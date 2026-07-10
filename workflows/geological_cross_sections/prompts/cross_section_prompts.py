CROSS_SECTION_PROMPT = """
                Task:
                Determine whether the provided figure caption or annotation describes a subsurface cross section.
           Output:
           Return ONLY a JSON object in the following format:
           {{"geo": true or false, "reason": "short explanation"}}
           Rules for determining `geo`:
           1. Language handling:
             - Captions or annotations may contain Dutch terms.
                   - The caption includes terms for any subsurface cross section:
                     geological, geotechnical, geotechnisch, dwarsdoorsnede, doorsnede, dwarsprofiel,
                     dijkprofiel, bodemopbouw, stratigrafie, lithostratigrafie, grondprofiel.
                   - The figure shows subsurface layers: stratigraphy, soil layers, geological formations,
                     peat (veen), clay (klei), sand (zand), or other sediment types stacked vertically.
                   - Dike cross-sections (dijkdoorsnede, dwarsprofiel door de dijk) with soil layers - return true.
                   - Borehole logs or CPT/CPTU arranged as a cross-section - return true.
                   - The axes indicate a cross-sectional subsurface plot:
                       * Vertical axis related to depth (diepte, depth, NAP, m)
                       * Horizontal axis related to distance/length (lengte, afstand, m)
                   - When structured annotation fields are provided, use image_type, is_subsurface_section,
                     and depth_axis_present as strong evidence.
           3. Annotation caution:
             - The annotation may contain incorrect labels.
             - Do NOT rely on the annotation alone.
             - The caption ALWAYS has priority over the annotation.
           4. When to return false:
             - A map, aerial image, horizontal plan view, or topographic map.
                   - A pure stability calculation diagram (D-Geo Stability schematisatie) without layering shown.
                   - A photograph of the field.
                   - A seismic section without geological interpretation.
                   - A chart, bar chart, pie chart, or other non-spatial plot.
                   - Sondeerbeeld or boring log shown as a single column only (not as a section).
                5. Examples that must return true:
                   - Example 1:
                     The image is a cross-sectional geological diagram showing a vertical section of the Earth's crust. It features a color-coded lithostratigraphy with various rock layers and faults. The diagram includes labels for different rock types such as 'NAWO', 'EC', 'BXDE', and 'KRWY', as well as faults like 'SBBL', 'EC', and 'NAWO'. The diagram also has a legend on the left side, which includes abbreviations for the rock types and faults. The horizontal axis is labeled 'Lithostratigraphy' and the vertical axis is labeled 'Lithological column'. The diagram is a detailed representation of the stratigraphic structure of the area, with a focus on the distribution of different rock types and faults within the sectioned rock.

                   - Example 2:
                     The image is a cross-sectional geological diagram showing various layers of rock and sedimentary formations. It features a vertical axis labeled 'Crevasse' with a scale indicating a length of 200 meters. The horizontal axis is not clearly labeled but shows a series of horizontal lines that likely represent different geological strata. The diagram includes a legend with symbols and colors that represent different types of rock formations and sedimentary layers. There is a dense concentration of lines and symbols in the central area, indicating a complex geological structure. The image is a detailed representation of a geological cross-section, commonly used in geology to study the stratigraphy and composition of the Earth's crust.
                   - Example 3 (geotechnical / dike):
                     Figuur 5.1 Dwarsdoorsnede door de dijk ten zuiden van Hoorn. Geotechnical cross-section
                     of a dike profile showing veen, klei, zand layers, borehole logs, and groundwater levels.
                     image_type: geotechnical_cross_section, is_subsurface_section: true, depth_axis_present: true.

                Caption: {caption}
                Annotation: {annotation}
                {structured_block}
"""
