# CircuitVision: Technical Evolution & System Enhancements (Post-NMS Introduction)

This document outlines significant technical advancements and architectural modifications within the CircuitVision application, primarily focusing on the image analysis pipeline, data processing workflows, and component interaction. Its purpose is to provide developers with a deeper understanding of how core functionalities have evolved.

## I. Phased Development Milestones: A Technical Summary

The development trajectory since the introduction of Non-Maximum Suppression (NMS) can be summarized in three key phases, each introducing critical technical capabilities:

1.  **Core Detection & Foundational AI Enhancements** (May 5-6, 2025):
    *   **YOLO Object Detection Refinement:** Introduced Non-Maximum Suppression (NMS) driven by confidence scores, enhancing the precision of initial component identification. (Commit `714d293d`, May 5)
    *   **Corner Detection Robustness:** Implemented improved corner detection algorithms with integrated fallback strategies to handle variations in image quality. (Commit `db0e3d05`, May 5)
    *   **Initial Gemini-Powered Value Extraction Structure:** Laid the foundational work for AI-driven component value extraction, including structural changes and new Gemini API integration. (Commit `eeca9ac8`, May 5)
    *   **SAM2 Integration Scaffolding:** Prepared the architectural groundwork for incorporating the Segment Anything Model 2 (SAM2).

2.  **Advanced Segmentation with SAM2 & Node Analysis Overhaul** (May 6-7, 2025):
    *   **SAM2 Model Integration for Segmentation:** Successfully integrated SAM2 to perform high-fidelity instance segmentation, enabling precise delineation of circuit board areas. (Merge `83a49854`, May 7; V2_SAM branch commits May 6-7)
    *   **Pixel-Based Corner Detection Algorithm:** Overhauled node identification by replacing Harris corner detection with a custom pixel-based algorithm, improving robustness. (Commit `a62992d7` from V2_SAM branch, May 6)
    *   **Node Analysis Adaptation for SAM2:** Refined node detection and connection algorithms to operate effectively on the detailed segmentation data provided by SAM2. (Part of SAM2 integration, May 6-7)

3.  **Intelligent Cropping, Netlist Completion, & System Finalization** (May 7-8, 2025):
    *   **Mask-Driven Intelligent Cropping:** Implemented intelligent cropping of the image and SAM2 masks based on identified circuit extent, optimizing subsequent analyses. (Commits: `85f64fca`, `79e6c102`, `dbc0a945` - all May 8)
    *   **Gemini Value Extraction Completion & Netlist Refinement:** Finalized the two-stage netlist generation with optimized Gemini prompting for value extraction and robust filtering/parsing for SPICE-compatible output. (Gemini prompt `9b321d16` - May 8; Netlist fixes `57d5db22` - May 7, `12dce171` - May 8, `681df4da` - May 8)
    *   **Image Preprocessing (EXIF Handling):** Integrated EXIF data parsing for automatic image orientation correction. (Commit `a1d51443`, May 7)
    *   **Workflow Automation (Auto-Analysis):** Re-architected the UI for event-driven analysis auto-triggering on file upload. (Commit `e6aeebcf`, May 7)
    *   **Analysis Pipeline Orchestration:** Restructured main application logic for a clearer sequence of operations. (Commit `c2bf78df`, May 7)
    *   **Model/Path Management & Dockerization:** Enhanced path handling for models and optimized Docker configurations. (Pathing `81989c85` - May 7; Docker `2656fcb2` - May 8, `c48840df` - May 7)
    *   **Logging & Error Handling Improvements:** Increased logging detail and improved error handling throughout the application. (Ongoing, with notable contributions from commits `0919b581`, `a51ec07b`, `f268692e` on May 8)

## II. Core Analysis Pipeline: Architectural and Algorithmic Enhancements

### A. Advanced Component Detection (YOLO-based)

#### 1. Non-Maximum Suppression (NMS) Logic Enhancement
*   **Previous State:** The YOLO object detection stage could yield multiple, overlapping bounding boxes for a single component. Standard NMS, relying solely on Intersection over Union (IoU), did not always select the most confident detection.
*   **Technical Enhancement:** The NMS algorithm was modified to incorporate **confidence scores** as a primary sorting and filtering criterion, alongside IoU. This ensures that bounding boxes with higher detection confidence are prioritized, leading to a significant reduction in redundant detections and an increase in the precision of component localization. (Tracked in commit `714d293d`)

#### 2. Dynamic Bounding Box Coordinate Adjustment Post-Cropping
*   **Challenge:** If image cropping (e.g., via SAM2) occurred after YOLO detection, the absolute bounding box coordinates from YOLO would become misaligned with the new, smaller image dimensions, corrupting component localization for downstream processes.
*   **Solution:** Implemented a coordinate transformation module. This module dynamically recalculates YOLO bounding box coordinates relative to the origin and dimensions of the cropped `image_for_analysis`. This ensures that component locations remain accurate even after SAM2-based intelligent cropping, preserving data integrity for subsequent analysis stages like node detection and value extraction.

### B. SAM2 for High-Fidelity Segmentation & Intelligent Cropping

#### 1. Transition to Instance Segmentation with SAM2
*   **Previous State:** The system utilized global image analysis or less sophisticated segmentation methods, which often struggled to accurately isolate the main circuit board from complex backgrounds or surrounding visual noise.
*   **Technical Enhancement:** Integrated the **Segment Anything Model 2 (SAM2)** (Hiera Large variant) for high-fidelity instance segmentation. The integration involved:
    *   Adding `sam2` (via git repository) and `peft` dependencies.
    *   Implementing SAM2 model loading in `CircuitAnalyzer` via a helper function (`get_modified_sam2` in `sam2_infer.py`). This process loads the base SAM2 architecture and weights (`sam2.1_hiera_l.yaml`, `sam2.1_hiera_large.pt`).
    *   Applying Parameter-Efficient Fine-Tuning (PEFT) using LoRA (rank 4, alpha 16) to specific transformer layers within the SAM2 model, allowing adaptation without retraining the entire model.
    *   Utilizing a custom wrapper (`SAM2ImageWrapper`) around the PEFT-modified model. This wrapper incorporates trainable prompt embeddings, enabling image-only segmentation inference suitable for this application.
    *   Loading separately trained fine-tuned weights (`best_miou_model_SAM_latest.pth`) into the final wrapped/PEFT model structure.
    *   Implementing a `segment_with_sam2` method in `CircuitAnalyzer` that leverages `SAM2Transforms` for image preprocessing (Resize, Normalize) and mask postprocessing (Interpolation to original size, Thresholding to binary).
    *   Integrating the `segment_with_sam2` call into the `get_node_connections` workflow, using the resulting binary mask as the precise input for subsequent steps like component area removal and contour finding.
    This shift to SAM2 provides a much cleaner and more accurate delineation of conductive paths compared to previous segmentation methods. (Refer to merge `83a49854` and related `V2_SAM` branch commits)

#### 2. Intelligent Cropping Workflow Based on SAM2 Masks
*   **Previous State:** Analysis was conducted on the entire uploaded image, leading to unnecessary computational load on irrelevant background areas and potentially impacting the accuracy of localized feature detection due to scale and noise.
*   **Implemented Workflow:**
    1.  An initial SAM2 segmentation is performed on the full image to determine the extent of the main circuit components.
    2.  The system then **intelligently crops both the visual image and the SAM2 segmentation mask** based on this identified extent, with configurable padding added to ensure no relevant parts are cut off. (Commits: `85f64fca`, `79e6c102`, `dbc0a945`)
    3.  YOLO bounding box coordinates are dynamically adjusted to the new cropped image dimensions. All subsequent analyses (node detection, value extraction via Gemini using an enumerated version of the cropped image, etc.) are performed on this focused, cropped region, leading to improved processing speed and more accurate results.
    *   **Refinement for Text Preservation (May 11, 2025):** To specifically address instances where component values or other relevant text near the circuit were being inadvertently cropped, the logic within `crop_image_and_adjust_bboxes` in `src/circuit_analyzer.py` was further enhanced:
        *   **Dynamic Skip for Focused Images:** If the initial `sam_extent_bbox` (the area identified by SAM2 as containing the circuit) already covers a large percentage (e.g., >75%) of the total image, the system now bypasses the cropping step. This preserves the original view when the image is already tightly focused on the circuit and its immediate surroundings.
        *   **Text-Aware Window Expansion:** When cropping does occur, the system iterates through all bounding boxes identified by the YOLO model as belonging to the `'text'` class. If such text boxes are located in proximity to the `sam_extent_bbox` (i.e., they overlap an area defined by the `sam_extent_bbox` expanded by the general `padding` value), the calculated crop window is dynamically expanded. This expansion ensures these text elements are fully included, with an additional specific `text_inclusion_padding` (e.g., 15 pixels) applied around them to prevent any clipping. This ensures critical textual information is retained alongside the cropped circuit.

#### 3. YOLO-Driven Cropping Pipeline Refinements (May 13, 2025)
*   **Shift to Exclusive YOLO-Based Crop Initiation:** The primary decision to crop the input image is now exclusively driven by the analysis of YOLO component detections. The `crop_image_and_adjust_bboxes` method in `CircuitAnalyzer` no longer uses `sam_extent_bbox` (from SAM2) as a fallback for initiating a crop. If YOLO components do not form a viable basis for cropping (e.g., no components detected, or no significant cluster found), the original image dimensions are retained for subsequent analysis.
*   **Sequential Processing:** The analysis pipeline (`run_segmentation_and_cropping` in `analysis_pipeline.py`) was restructured to first perform this YOLO-driven crop. If SAM2 segmentation is enabled, it is then executed on the (potentially) YOLO-cropped image, ensuring the SAM2 mask aligns with the adjusted image canvas.
*   **Adaptive Clustering Threshold for YOLO Components:** To improve the accuracy of identifying the main circuit body from YOLO detections, the `clustering_prox_threshold` within `crop_image_and_adjust_bboxes` was made adaptive. It is now calculated based on the average diagonal size of the detected `component_type_bboxes`. Specifically, the threshold is set to `max(int(average_diagonal * 2.5), 40)`, allowing the clustering to be more sensitive to the scale and density of components and preventing distant, isolated components from being incorrectly grouped with the main circuit.
*   **Enhanced Clustering with Junction Inclusion (May 15, 2025):** The cropping logic in `crop_image_and_adjust_bboxes` was further refined to improve the accuracy of identifying the main circuit body:
    *   **Junctions in Clustering Graph:** The set of elements used for graph-based clustering (`elements_for_clustering`) was expanded to include bboxes of class 'junction', in addition to other actual components (excluding text, explanatory, etc.). This allows the clustering algorithm to form more structurally sound component groups by directly utilizing junctions as connection points.
    *   **Revised Adaptive Proximity Threshold:** The calculation of `clustering_prox_threshold` was updated. It now prioritizes the average diagonal size of *non-junction components* for a more stable reference (multiplier `2.0`, min `30px`). If only junctions are available, their average size is used (multiplier `2.5`, min `20px`). This makes the threshold more sensitive to the actual component sizes while still adapting if only small connecting elements are present.
    *   **Refined Cluster Scoring:** When scoring clusters for text association, only *actual components* (not junctions) within a cluster are considered for having nearby text. This ensures that the preference for clusters with labeled components is maintained, even though junctions now contribute to the cluster formation.

#### 4. Fallback Strategy for SAM2 Unavailability
*   **Challenge:** If the SAM2 models were not configured, missing, or failed to load, the system could either fail or produce degraded results due to dependencies on segmentation.
*   **Resilience Mechanism:** Implemented a conditional check for SAM2 model availability and successful initialization. If SAM2 cannot be utilized, the system gracefully **reverts to using the original, uncropped image** for the entire analysis pipeline, ensuring operational continuity, albeit without the benefits of intelligent cropping.

### C. Enhancements in Node Analysis and Connectivity Mapping

#### 1. SAM2 Mask-Guided Targeted Node Detection
*   **Previous State:** Node detection algorithms processed either the entire image or a crudely defined ROI, often including noise from component bodies or irrelevant background areas, which could reduce the accuracy of trace and connection identification.
*   **Technical Enhancement:** Node connection analysis now operates on a **refined input derived by processing the cropped SAM2 binary mask**. Specifically, a mask manipulation step is performed where areas occupied by detected components (using their adjusted YOLO bounding boxes on the cropped image) are "emptied" (subtracted) from the SAM2 mask. This ensures that node and trace analysis algorithms focus exclusively on the conductive paths, leading to more precise node identification and connection mapping.

#### 2. Overhaul of Corner Detection Algorithm
*   **Previous State:** The system predominantly used Harris corner detection for identifying potential node points. This method exhibited limitations with noisy images or certain circuit board textures, sometimes leading to missed or spurious detections.
*   **Technical Enhancement:** The Harris corner detection algorithm, along with its subsequent DBSCAN clustering of detected corners, was entirely removed from the node identification process. The logic for associating components with conductive paths (contours) was modified to directly check for proximity between a component's bounding box and any point along the entirety of a contour's path, rather than relying on a pre-computed sparse set of corner points. This change moves towards a more exhaustive pixel-level assessment of connectivity. (Tracked in commit `a62992d7` from `V2_SAM` branch)

#### 3. Fortification of Corner Detection Robustness in `CircuitAnalyzer`
*   **Challenge:** Edge cases in coordinate data (e.g., empty sets after filtering) or failures in clustering algorithms (e.g., DBSCAN not finding clusters) could lead to runtime errors or suboptimal node localization.
*   **Implemented Safeguards (within `CircuitAnalyzer`):**
    *   **Pre-emptive Data Validation:** Added checks for empty coordinate sets before attempting scaling or clustering operations, preventing runtime errors.
    *   **Clustering Fallback:** Implemented a fallback mechanism: if the density-based clustering algorithm (e.g., DBSCAN) fails to produce a valid result (e.g., no clusters found, or all points classified as noise), the system utilizes the original, unclustered corner points. This ensures that the analysis can proceed even if clustering is not optimal.
    *   **Enhanced Diagnostics:** Incorporated more descriptive warning messages during the corner detection phase to facilitate debugging of complex or problematic images. (Tracked in commit `db0e3d05`)

### D. Netlist Generation and AI-Powered Value Extraction (Multi-Stage AI Process)

The generation of the final, usable netlist involves a sophisticated multi-stage process, leveraging different AI models for specific tasks, significantly enhanced by the changes in commit `orin`. The `editable_netlist_content` session state variable was also introduced in commit `orin` to store the current netlist text as it evolves through these stages, serving as the primary source for UI display and subsequent SPICE analysis.

#### 1. Stage 1: LLaMA-Powered Semantic Direction Enrichment (Commit `orin`)
*   **Purpose:** To automatically determine the semantic orientation of directional components (e.g., anode/cathode for diodes, positive/negative terminals for polarized capacitors or sources) *before* full netlist generation. This helps in creating a more accurate initial netlist, especially regarding the order of connection nodes.
*   **Technical Implementation (Commit `orin`):**
    *   **Timing:** This step occurs after the initial YOLO component detection and Non-Maximum Suppression (NMS), but *before* SAM2-based intelligent cropping. It operates on the `bboxes_orig_coords_nms` (bounding boxes in original image coordinates).
    *   **Mechanism:** The `analyzer._enrich_bboxes_with_directions` method is called. This method internally uses a LLaMA model (accessed via the Groq API client) to analyze image patches corresponding to each detected component.
    *   **Output:** The LLaMA model provides a `semantic_direction` (e.g., "LEFT_TO_RIGHT", "TOP_TO_BOTTOM", "ANODE_LEFT", "CATHODE_RIGHT") which is then added as an attribute to the respective bounding box dictionary.
    *   **Preservation:** This `semantic_direction` attribute is preserved through subsequent deep copies and adjustments of bounding boxes if/when image cropping occurs.
    *   **Utilization:** The `generate_netlist_from_nodes` function in `CircuitAnalyzer` utilizes this `semantic_direction` to infer the correct order of `node_1` and `node_2` for directional components when constructing the initial netlist. The resulting text of this netlist (valueless but with LLaMA-informed directions) is the first content to populate `st.session_state.editable_netlist_content`.
    *   **Comparison Netlist:** For debugging and assessing the impact of LLaMA directions, a separate version of the initial netlist is generated *without* applying these semantic directions (`valueless_netlist_text_no_llama_dir`).
*   **Fallback:** If the LLaMA enrichment step fails or the Groq client is unavailable (e.g., `GROQ_API_KEY` missing or `analyzer.groq_client` is not properly initialized), the system logs a warning and proceeds without semantic directions. In this case, the netlist generation relies on default node ordering.

#### 2. Stage 2: Gemini-Powered Component Value and Type Extraction (VLM)
*   **Previous State (Value Extraction):** Component values were often not extracted, or the system relied on rudimentary OCR or template matching, which resulted in frequent omissions or inaccuracies in the final netlist.
*   **Technical Enhancement (Multi-Stage Process):**
    *   **Foundation & Initial API Integration (Commit `eeca9ac8`):** The groundwork for AI-powered value extraction was laid. This involved:
        *   Establishing the project structure by moving core modules into a `src` package.
        *   Integrating the `google-genai` library (replacing `google-generativeai`).
        *   Implementing the initial `gemini_labels` utility function using the updated `google-genai` SDK (client initialization, `client.models.generate_content` call, newer model specification `gemini-2.5-pro-exp-03-25`, and configuration). This provided the basic capability to send an enumerated image to Gemini and receive component information.
    *   **Prompt Optimization & Endpoint Update (Commit `9b321d16`, potentially others):** The process was refined further:
        *   The prompt sent to the Gemini model was significantly optimized for better accuracy and structured JSON output (tracked in `9b321d16`).
        *   An alternative endpoint via OpenRouter (`gemini_labels_openrouter`) was added (likely via merge `83a49854` or related commits), providing flexibility.
    *   **Integrated Workflow:** The full multi-stage process was established, involving:
        1.  Generating an initial "valueless" netlist based on geometric analysis **and LLaMA-derived semantic directions (Stage 1)**.
        2.  Creating an enumerated version of the (potentially cropped) analysis image (`enum_img`).
        3.  Submitting this `enum_img` to the selected Gemini endpoint (`gemini_labels_openrouter` as per commit `orin`'s `app.py` changes) using the optimized prompt.
        4.  Parsing the structured JSON response from Gemini. The raw response from the VLM is stored in `st.session_state.active_results['vlm_stage2_output']` for debugging purposes (introduced in commit `orin`).
        5.  Enriching the initial netlist with the extracted component types and values (using `analyzer.fix_netlist` which correlates results via component IDs/UIDs). The `st.session_state.editable_netlist_content` is then updated with the text of this new, value-enriched netlist.

#### 3. Stage 3: Netlist Data Refinement and Validation
*   **Challenge:** The raw netlist, even after Gemini enrichment, could contain entries with `None` for values, or exhibit improperly formatted lines for specific component types (e.g., current sources lacking complete node connection data).
*   **Solution:** Implemented robust correlation, filtering, and validation logic:
    *   **Correlation & Initial Fixes (Commit `57d5db22` from V2_SAM):** The `fix_netlist` function was significantly enhanced to correlate Gemini's output (based on visual IDs) with the geometrically derived netlist components (using `persistent_uid` via the enumerated bounding boxes). This commit implemented the core logic for updating component `value` (if initially None), correcting `class` based on Gemini's identification, recalculating `component_num` upon class change, and specifically handling ground (`gnd`) connections by setting `node_2` to 0 and adjusting string formatting.
    *   **Independent Source Value Validation (Commit `681df4da`):** Added specific checks within `fix_netlist` to invalidate (set to `None`) values provided by Gemini for independent voltage or current sources if the value was non-numeric (e.g., an alphabetical variable name where a number was expected).
    *   **Final Null Value Filtering (Commit `12dce171`):** Implemented a post-processing step in `app.py` *after* `fix_netlist` to explicitly remove any remaining lines from the netlist where the component `value` was `None` or the string `"None"`, ensuring a cleaner final output.
    These refinements result in a more accurate and SPICE-compatible netlist. (Commits: `12dce171`, `681df4da`, `57d5db22`)

*   **Refinement for AC Source Detection and Netlist Inclusion (May 12, 2025 - Interactive Debugging Session):**
    *   **Problem:** AC voltage sources misclassified by YOLO as `'terminal'` were being incorrectly handled (e.g., treated as part of a wire/node during mask processing or ignored during initial netlist generation), leading to their omission from the final netlist and subsequent incorrect DC SPICE analysis.
    *   **Multi-faceted Solution:**
        *   **Introduction of Connectivity-Based Reclassification:**
            *   A new method, `reclassify_terminals_based_on_connectivity`, was added to `CircuitAnalyzer`. This method analyzes components initially labeled `'terminal'` by YOLO. If such a component is found to be connected to two or more distinct circuit nodes, its class is programmatically changed (e.g., from `'terminal'` to `'voltage.dc'`).
            *   This reclassification step was integrated into the `run_initial_detection_and_enrichment` function in `src/analysis_pipeline.py`. The availability of `original_image_pil` (used by the reclassification method) in the session state was also ensured by updates in `process_new_upload`.
        *   **Adjustments in `CircuitAnalyzer` to Support Reclassification and Downstream Processing:**
            *   **`__init__`:** Removed `'terminal'` from `self.non_components` to allow these components to reach the new reclassification logic and subsequent VLM stage. (The LLaMA stage's readiness to process `voltage.dc` components was previously established through dynamic class list generation).
            *   **`get_node_connections`:** Modified `components_to_preserve_locally` to exclude `'terminal'`, ensuring correct mask generation for components post-reclassification (e.g., preventing a source body from being treated as a wire).
            *   **`generate_netlist_from_nodes`:** Removed `'terminal'` from `is_ignorable_class` to ensure that components, whether reclassified by connectivity or later by the VLM, are included in the initial netlist.
    *   **Impact:** These coordinated changes ensure that an AC voltage source, even if misclassified by YOLO, is correctly handled throughout the pipeline: its visual area is appropriately excluded from wire masks, and it is included in the netlist generation process where its type and value can be accurately determined by the VLM. This directly addresses the problem of missing AC sources and incorrect DC analysis mode detection.

### E. Component Enumeration and Visualization Enhancements (May 15, 2025 - Ongoing Interactive Refinement)
*   **Optimized Enumeration Number Placement:** The `find_optimal_position` helper within `enumerate_components` in `src/circuit_analyzer.py` was significantly refactored to:
    *   Prioritize placing numbers immediately adjacent to components.
    *   Avoid overlaps with other components, other numbers, and existing schematic text.
    *   Dynamically calculate the best position based on Euclidean distance to the component center from a set of candidates.
    *   Initially, background-aware scoring was used, but this was later removed to simplify logic and focus on geometric placement, then reintroduced with distance-based sorting as the primary factor.
*   **Reduced Enumeration Font Size:** The font scale and thickness for enumeration numbers in `src/circuit_analyzer.py` were made smaller to reduce clutter and overlap. The calculation was changed from `font_scale = max(0.5, image_height / 700.0)` and `thickness = int(max(1, image_height / 400.0))` to `font_scale = max(0.4, image_height / 900.0)` and `thickness = int(max(1, image_height / 600.0))`.
*   **Conditional Component Numbering:**
    *   Implemented logic in `enumerate_components` (within `src/circuit_analyzer.py`) to only assign a visual enumeration number to a component if there is an existing text element (like a value or label) in close proximity to that component.
    *   A new helper function `are_bboxes_proximal(bbox1, bbox2, proximity_threshold)` was introduced to determine if two bounding boxes are close enough (either overlapping or within a specified pixel distance of each other\'s edges). This is used to check for nearby text.
    *   This change aims to reduce visual noise by not numbering components that are likely decorative or don\'t have explicit values/labels shown on the schematic.

## III. User Interface (UI), Visualization, and Workflow Enhancements

### A. Streamlined, Event-Driven Workflow Automation
*   **Previous State:** The workflow required users to upload a file and then manually initiate the analysis via a "Start Analysis" button.
*   **Technical Enhancement:** The system was re-architected to **auto-trigger the entire analysis pipeline immediately upon successful file upload**. This was achieved by implementing an event listener or callback mechanism tied to the file upload completion event. The manual "Start Analysis" button was removed, simplifying user interaction and accelerating the workflow. A custom loading animation provides real-time visual feedback during the processing stages. (Tracked in commit `e6aeebcf`)

### B. Enhanced Results Visualization and Data Presentation
*   **Detailed Performance Metrics:** The UI now renders detailed timings for each major stage of the analysis pipeline (e.g., YOLO, SAM2 Segmentation, Cropping, Node Analysis, Netlist Generation), offering insights into performance characteristics.
*   **Comprehensive Image Details & EXIF Data Handling:**
    *   The original uploaded image is displayed alongside its fundamental properties (dimensions, format, color mode, filename).
    *   **EXIF Data Integration & Processing:**
        *   **Challenge:** Ignored EXIF metadata, especially the `Orientation` tag, could lead to images being processed in an incorrect orientation, affecting analysis accuracy.
        *   **Solution:** Integrated an EXIF parsing library. The system now extracts and displays key EXIF tags, including `Orientation` and `Software`. Crucially, images are **automatically rotated to their correct upright orientation** based on the EXIF `Orientation` tag *before* any analysis is performed. This image normalization step ensures consistency and accuracy for all subsequent processing. (Tracked in commit `a1d51443`)
*   **Component Detection Visualization:** An annotated version of the (cropped) `image_for_analysis` is displayed, featuring bounding boxes around all detected components. Component statistics, including counts and average confidence scores per type, are also presented.
*   **Node Analysis Visualization Suite:**
    *   The final node connection graph/visualization is rendered.
    *   The SAM2 segmentation output (typically a colored instance mask) is displayed, allowing verification of the segmentation quality.
    *   An expandable UI section provides access to **intermediate debug images** from the node analysis module. This includes the "Emptied Mask" (the SAM2 mask after component areas have been removed), the "Enhanced Mask" (potentially after morphological operations), and the "Contour Image" (used for trace finding).
*   **Comparative Netlist Display:** The UI presents the **initial netlist (informed by LLaMA semantic directions from Stage 1 of netlist generation)** and the **final, value-enriched netlist (after VLM Stage 2 processing)** side-by-side, using `st.code` with "verilog" language highlighting. This allows users to track the netlist evolution from its initial structural form to the final, analyzable version.
*   **LLaMA Semantic Direction Debug (Commit `orin`):** A new expander titled "↗️ Debug: LLaMA Directions" was added within the "Component Detection" column. It displays a table of components (from `st.session_state.active_results['bboxes']`, which are relative to `image_for_analysis`) with their `persistent_uid`, YOLO class, and the `semantic_direction` determined by the LLaMA model in Stage 1 of netlist generation. This aids in understanding how component orientations were inferred prior to node ordering in the initial netlist.
*   **Initial Netlist Comparison Debug (Commit `orin`):** An expander "🔍 Differences in Initial Netlists (LLaMA vs. No LLaMA)" was introduced under the main netlist display. If the LLaMA-directed initial netlist (`valueless_netlist_text`) differs from one generated without LLaMA directions (`valueless_netlist_text_no_llama_dir` - generated internally for this comparison), this section shows a line-by-line diff, helping assess the impact of the LLaMA Stage 1 enrichment.
*   **VLM Interaction Debug (Commit `orin` enhancement):** The expander for debugging the VLM stage (Stage 2 of netlist generation) was enhanced and titled "🔍 Debug: VLM". It now displays:
    *   The **enumerated image** (`enum_img` from `st.session_state.active_results`) that was dispatched to the VLM (Gemini) model for value and type extraction.
    *   The **raw VLM analysis output** (the list of dictionaries/JSON received from Gemini) stored in `st.session_state.active_results['vlm_stage2_output']`, formatted as a Python list of dicts using `st.code`. This provides direct insight into the VLM's response before it's parsed and integrated by `fix_netlist`.
*   General UI styling and layout improvements were implemented for a more intuitive and informative user experience.

### C. SPICE Analysis Integration
*   The SPICE simulation functionality remains available, now utilizing the higher-fidelity, value-enriched final netlist as its input.

## IV. System Process, Configuration, and Stability Improvements

### A. Refined and Sequential Analysis Pipeline Orchestration
*   **Previous State:** The sequence of analysis operations within the codebase (`app.py`) might have been less optimally ordered or harder to trace, potentially leading to inefficiencies or subtle data dependency issues. The final netlist, including AI-powered value extraction, was generated automatically in one sequence.
*   **Technical Restructuring:** The main application logic in `app.py` was refactored. The generation of the final, value-enriched netlist (which involves sending an enumerated image to the Gemini model for component type and value extraction) was separated from the initial automated analysis pipeline. This final enrichment step became a user-triggered action via a new 'Get Final Netlist' button, deferring the potentially time-consuming AI call. The automated pipeline now focuses on the following core sequence (Tracked in commit `c2bf78df`):
    1.  **Image Ingestion & Preparation:** Load the image, handle EXIF orientation (if applicable at this stage of development), and save a working copy.
    2.  **Initial Component Detection:** Perform YOLO detection on the original image, followed by confidence-based NMS.
    3.  **Node Analysis:** Conduct node analysis to determine connectivity. (The specifics of segmentation, e.g., SAM2 usage, would depend on its integration status prior to or within this commit, but this commit does not introduce the SAM2-based *extent cropping* or YOLO bounding box adjustment relative to such a crop).
    4.  **Initial Netlist Generation:** Generate the initial, "valueless" netlist from detected components and their geometrically inferred connections.
    5.  **Preparation for AI-Enrichment:** Create and store an enumerated version of the original image (displaying component IDs) to be used later if the user triggers the final netlist generation with Gemini.

### B. Enhanced Model and Asset Path Management
*   **Challenge:** Hardcoded or less flexible model paths could lead to deployment issues, particularly in containerized or diverse operating system environments. Docker configurations may not have been fully optimized.
*   **Improvements Implemented:**
    *   Increased the robustness of path handling for YOLO and SAM2 models. This included specific adjustments for Linux/Ubuntu environments, such as ensuring correct SAM2 configuration paths for frameworks like Hydra. (Tracked in commit `81989c85`)
    *   **Startup Integrity Checks:** Implemented checks during application startup for the presence of essential SAM2 model files. If files are not found, warnings are issued, and SAM2-dependent features are gracefully disabled, preventing application crashes due to missing assets.
    *   **Docker Optimization:** Updated and refined Docker configurations (`Dockerfile`, `docker-compose.yml`, etc.) for improved build efficiency, smaller image sizes, better portability, and more reliable dependency management. (Commits: `2656fcb2`, `c48840df`)

### C. Comprehensive Logging and Error Handling Enhancements
*   **Previous State:** Logging was potentially sparse in certain modules, and error handling might have been too generic, complicating debugging and issue diagnosis. Handling of problematic input files (e.g., missing or corrupt images) could result in ungraceful application failures.
*   **Technical Improvements:**
    *   **Granular Logging:** Significantly increased the detail, scope, and consistency of logging across the application's lifecycle. This provides better traceability for the analysis process and aids in pinpointing issues.
    *   **Robust Error Handling:** Implemented more specific and resilient error handling mechanisms, particularly during critical phases like model loading and intensive analysis steps.
    *   **Graceful Failure on Input Issues:** Improved the handling of edge cases related to input data, such as attempts to process missing or corrupt image files. The application now fails more gracefully, providing informative error messages to the user or logs.
    *   **Log Verbosity Reduction (Commit `orin`):** Suppressed verbose logging output from the `groq._base_client` by setting its log level to `WARNING`. This helps to reduce noise in the application logs, making it easier to find relevant information.
    *   **Log Message Clarification (Commit `orin`):** An existing logging message related to the automatic processing of example images was clarified. The message now more accurately reflects the condition where an example is not processed because the last processed item was an upload, even if the widget selection for the example itself did not change.
    *   *Note: The changes in commits `0919b581` ("caption"), `a51ec07b` ("classes"), and `f268692e` ("44") are understood to contribute to these overarching stability and refinement efforts. More specific technical details for these commits would require further code review.*

## V. Fixes (December 14, 2026)

Details, test results and a before/after figure are in [docs/FIXES.md](docs/FIXES.md).

*   **Wire-to-part connections:** `is_point_near_bbox` now measures the distance to the box on both axes. Before, a wire in line with a box edge could attach from across the image.
*   **Crossing wires:** `_get_wire_groups` keeps two wires apart where YOLO finds a crossover, instead of merging them into one node.
*   **Source direction:** `src/source_direction.py` reads the + sign or the arrow inside each source with image processing, and `set_direction` orders the nodes from it. The vision model's answer is used only when the drawing is unclear, and for batteries (until VIII) and diodes. The result warns when a direction couldn't be read.
*   **Mega values:** `1M` on a resistor is written as `1Meg`, because SPICE reads `M` as milli.
*   **Value reader:** `read_component_labels` replaces `gemini_labels_openrouter` and can call OpenRouter or Groq (`CV_VALUE_MODEL`).
*   **Deployment:** added `ecosystem.config.js` for PM2. The server loads `.env` itself at startup.
*   **Cache:** `PIPELINE_VERSION` is now 4, so older cached results are analysed again.
*   **Homepage:** new "What it can read" section, based on [docs/LIMITATIONS.md](docs/LIMITATIONS.md).
*   **Examples:** four new circuits: three-mesh AC, flipped source, sideways source and Wheatstone bridge.
*   **Phasor plot:** it now uses each phasor's real angle. Before, the plot dropped the imaginary part and drew every phasor along the horizontal axis; the numbers in the tables were right.
*   **Phone layout:** all example cards and result tabs are visible without swiping, buttons are finger-sized, the limitation lists fold, and a simulation scrolls to its results.
*   **Sine-wave sources:** `is_sine` recognises a sine wave inside a source. A lone AC source no longer gets the "No + sign" warning, and a + misread inside the wave is ignored.
*   **Example values:** `examples/values.json` holds the checked values of every example, matched by position on the drawing. Examples never call the vision model, also after a `PIPELINE_VERSION` change. A new example needs an entry there.
*   **Loading:** images hold their space and shimmer until they arrive, and photos are served as WebP. `ValueReader.jsx` shows the numbered parts while the model reads, then fills in the values.
*   **Failed value requests** are no longer cached, so they can be retried.
*   **Footer:** links to the team, the code, the docs and the tools the app is built with.

## VI. Debug views, light mode and new figures (December 15, 2026)

*   **Pipeline tab:** replaces the Nodes tab. One compact card per stage (input, detection, crop, wires, nodes, source directions, netlist) with its time, a few facts and its images. The Overview shows confidence and time per step as bars.
*   **Source direction debug image:** `src/direction_debug.py` draws each source in the drawing, turned upright, its pen strokes and circle, the + crossing, − stroke or arrow found, and the votes, with both readings (as a voltage and as a current source). `source_direction.py` only exposes its masks through `cleanings`, `_sign_parts` and `_arrow_parts`; its answers are unchanged (checked on 360 readings from the cached results).
*   **Back from the Streamlit app:** a crop image (every YOLO box, the part cluster, the value labels that widened the crop, and the final window), the crop facts, and the image details (format, size, file size, EXIF tags and whether the photo was turned).
*   **Light mode:** follows the system theme until the header button is used, then remembers the choice. Colours are CSS variables; in light mode the green is darker so text stays readable.
*   **Homepage:** shorter "What it can read" lists, with a link to [docs/LIMITATIONS.md](docs/LIMITATIONS.md).
*   **README figures:** the four Excalidraw phase figures (3 to 13 MB each) are replaced by figures drawn from a real run by `tools/figures/make_phase_figures.py` (about 60 KB each, dark and light).
*   **Cache:** `PIPELINE_VERSION` is now 6.

## VII. Crossings and source directions drawn by the page (December 15, 2026)

*   **Source directions:** the debug view is no longer one picture with text drawn by PIL. `src/direction_debug.py` returns four small pictures per source and its votes as data, and the page draws one card per source in its own font and theme: the votes as bars with the 9 needed marked, both readings, and after the values are read whether the pixels or the vision model set the direction (`final.sources`). A transistor is only checked in case it is a sideways source, so it is left out when no circle is found.
*   **Crossing wires in the Pipeline tab:** `_get_wire_groups` records what it did at each crossover box (kept apart, joined by a dot, joined again, or not four wires), and `src/crossing_debug.py` draws the drawing, the wires entering the box and the nodes after. The stage only shows when YOLO found a crossing.
*   **New example:** *Crossing wires*, two loops whose wires cross without a dot, drawn by `tools/generate_examples.py`, with checked values in `examples/values.json`.
*   **README:** a "What's new in December 2026" section, crossing wires and source direction as their own parts of phase 2, with screenshots of the app; the phase 2 figure has a crossing panel.
*   **Cache:** `PIPELINE_VERSION` is now 7.


## VIII. Battery polarity from the pixels, symbol standards and a project page (December 15, 2026)

*   **Batteries:** `read_battery` in `src/source_direction.py` finds a battery's + from its longer end plate, in 12 clean-ups, instead of asking the vision model. On 49 hand-drawn CGHD batteries read both ways up: 70 of 98 right, 28 not sure, none wrong. The vision model is still the fallback when it isn't sure. `battery_panels` in `src/direction_debug.py` draws the battery's card in the *Pipeline* tab: the end plates found and the plate vote.
*   **Symbol standards:** [docs/LIMITATIONS.md](docs/LIMITATIONS.md), the README and the homepage now say that IEEE/ANSI and IEC/DIN symbols are both read, since CGHD contains both, and that an IEC source with its + beside the symbol gets its direction from the vision model.
*   **Project page:** `index.html` (with `site/` and `.nojekyll`) is the page at jawadk.me/CircuitVision/, in place of the README rendered by Jekyll.
*   **Cache:** `PIPELINE_VERSION` is now 8.
