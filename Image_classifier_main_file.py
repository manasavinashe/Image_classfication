import streamlit as st
from streamlit_drawable_canvas import st_canvas
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.path import Path
from datetime import datetime
import tifffile
import imageio

st.set_page_config(page_title="Satellite Image Classification", layout="wide")

# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------
def get_polygon_points(obj):
    """Extract clean polygon points from a drawable-canvas object."""
    raw_path = obj.get("path", [])
    points = []
    for cmd in raw_path:
        if isinstance(cmd, list) and len(cmd) >= 3 and isinstance(cmd[1], (int, float)):
            points.append({"x": cmd[1], "y": cmd[2]})
        elif isinstance(cmd, list) and len(cmd) == 2 and isinstance(cmd[0], (int, float)):
            points.append({"x": cmd[0], "y": cmd[1]})
    if len(points) >= 3 and points[0] != points[-1]:
        points.append(points[0])
    return points

def polygon_to_mask(poly_points, img_shape):
    """Convert polygon points from canvas to a boolean mask."""
    h, w = img_shape[:2]
    poly = [(p["x"], p["y"]) for p in poly_points]
    if len(poly) < 3:
        return np.zeros((h, w), dtype=bool)
    y_grid, x_grid = np.mgrid[0:h, 0:w]
    points = np.vstack((x_grid.flatten(), y_grid.flatten())).T
    path = Path(poly)
    mask = path.contains_points(points).reshape((h, w))
    return mask

def extract_pixels(img_np, mask):
    """Extract pixel RGB values from img based on boolean mask."""
    pixels = img_np[mask]
    return pixels

def compute_stats(training_data):
    """Compute mean, min, max for each class."""
    class_stats = {}
    for cls, pix_list in training_data.items():
        if len(pix_list) == 0: continue
        all_pixels = np.vstack(pix_list)
        class_stats[cls] = {
            "mean": np.mean(all_pixels, axis=0),
            "min": np.min(all_pixels, axis=0),
            "max": np.max(all_pixels, axis=0),
            "count": all_pixels.shape[0]
        }
    return class_stats

def mdm_classify(img_np, class_stats):
    """Minimum Distance to Mean classifier."""
    h, w, _ = img_np.shape
    pixels = img_np.reshape(-1, 3).astype(float)
    class_names = list(class_stats.keys())
    means = np.vstack([class_stats[c]["mean"] for c in class_names]).astype(float)

    diff = pixels[:, None, :] - means[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    labels = np.argmin(dists, axis=1) + 1  # 1-based class indices
    return labels.reshape(h, w), class_names

def parallelepiped_classify(img_np, class_stats):
    """Parallelepiped classifier."""
    h, w, _ = img_np.shape
    pixels = img_np.reshape(-1, 3)
    class_names = list(class_stats.keys())

    labels = np.zeros((pixels.shape[0],), dtype=np.int32) 

    for i, cls in enumerate(class_names, start=1):
        mn, mx = class_stats[cls]["min"], class_stats[cls]["max"]
        inside = np.all((pixels >= mn) & (pixels <= mx), axis=1)
        # Assign label only if currently unclassified (label == 0)
        labels[(labels == 0) & inside] = i

    return labels.reshape(h, w), class_names

def labels_to_rgb(label_img, class_names):
    """Convert class label mask into an RGB visualization."""
    h, w = label_img.shape
    cmap = plt.get_cmap('tab10')
    colors = (cmap(np.linspace(0, 1, len(class_names)))[:, :3] * 255).astype(np.uint8)

    out = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(1, len(class_names) + 1):
        out[label_img == i] = colors[i - 1]

    out[label_img == 0] = [200, 200, 200]  # gray for unclassified
    return out

def compute_additional_metrics(cm):
    """Compute producer/user accuracies per class and Cohen's kappa for confusion matrix cm."""
    metrics = {}
    if cm.size == 0:
        metrics['producer'] = []
        metrics['user'] = []
        metrics['kappa'] = 0.0
        metrics['overall_accuracy'] = 0.0
        return metrics

    total = cm.sum()
    diag = np.diag(cm).astype(float)
    row_sum = cm.sum(axis=1).astype(float)  # true totals
    col_sum = cm.sum(axis=0).astype(float)  # predicted totals

    producer = [ (diag[i] / row_sum[i] if row_sum[i] > 0 else 0.0) for i in range(len(diag)) ]
    user = [ (diag[i] / col_sum[i] if col_sum[i] > 0 else 0.0) for i in range(len(diag)) ]

    overall_acc = diag.sum() / total if total > 0 else 0.0

    pe = (np.dot(row_sum, col_sum)) / (total * total) if total > 0 else 0.0
    po = overall_acc
    kappa = (po - pe) / (1 - pe) if (1 - pe) != 0 else 0.0

    metrics['producer'] = producer
    metrics['user'] = user
    metrics['kappa'] = kappa
    metrics['overall_accuracy'] = overall_acc
    return metrics

def calculate_confusion_matrix(predicted_labels, class_names):
    """
    Calculates the confusion matrix and overall accuracy by comparing predicted 
    labels to the Ground Truth from stored test masks.
    CM format: rows = predicted, columns = truth
    """
    if "test_masks" not in st.session_state or not st.session_state.test_masks:
        return np.zeros((0, 0)), 0.0

    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    total_pixels = 0
    correct_predictions = 0

    name_to_index = {name: i for i, name in enumerate(class_names)}
    predicted_flat = predicted_labels.flatten()

    for true_name, mask_list in st.session_state.test_masks.items():
        if true_name not in name_to_index:
            continue

        true_index = name_to_index[true_name]
        
        for mask in mask_list:
            mask_flat = mask.flatten()
            predicted_subset = predicted_flat[mask_flat]
            predicted_indices = predicted_subset - 1
            valid_predictions = predicted_indices[predicted_indices >= 0]
            
            if valid_predictions.size > 0:
                total_pixels += valid_predictions.size
                # CM[predicted_index, true_index] = count
                for pred_index in range(num_classes):
                    count = np.sum(valid_predictions == pred_index)
                    cm[pred_index, true_index] += count
                correct_predictions += np.sum(valid_predictions == true_index)

    overall_accuracy = correct_predictions / total_pixels if total_pixels > 0 else 0.0
    return cm, overall_accuracy

def display_confusion_matrix(cm, class_names, accuracy, classifier_name=""):
    """Displays the confusion matrix in ENVI format with kappa coefficient."""
    if cm.size == 0:
        st.warning("No test pixels available for evaluation.")
        return None

    metrics = compute_additional_metrics(cm)
    kappa = metrics['kappa']
    
    # CM format: rows = predicted, columns = truth
    row_sum = cm.sum(axis=1)  # Predicted totals
    col_sum = cm.sum(axis=0)  # Truth totals
    total_all = cm.sum()
    
    # ENVI format: "Class" header, then truth class names
    header = ["Class"] + [name for name in class_names] + ["Total"]
    table_rows = [header]
    
    # Data rows (one per predicted class)
    for i, name in enumerate(class_names):
        row = [f"**{name}**"]
        for j in range(len(class_names)):
            value = int(cm[i, j])
            if i == j:
                row.append(f"**{value}**")  # Bold for correct
            else:
                row.append(str(value))
        row.append(f"**{int(row_sum[i])}**")  # Row total (predicted)
        table_rows.append(row)
    
    # Total row (truth totals)
    total_row = ["**Total**"]
    for j in range(len(class_names)):
        total_row.append(f"**{int(col_sum[j])}**")  # Column total (truth)
    total_row.append(f"**{int(total_all)}**")
    table_rows.append(total_row)
    
    # Format as markdown table
    table_md = "| " + " | ".join(table_rows[0]) + " |\n"
    table_md += "| " + " | ".join(["---"] * len(table_rows[0])) + " |\n"
    for row in table_rows[1:]:
        table_md += "| " + " | ".join(row) + " |\n"
    
        # ---- Producer's Accuracy Table ----
    producer_md = "### Producer's Accuracy (Ground Truth Based)\n"
    producer_md += "| Class | PA (%) |\n|---|---|\n"
    for cls, pa in zip(class_names, metrics['producer']):
        producer_md += f"| {cls} | {pa*100:.2f}% |\n"

    # ---- User's Accuracy Table ----
    user_md = "### User's Accuracy (Map-Classified Based)\n"
    user_md += "| Class | UA (%) |\n|---|---|\n"
    for cls, ua in zip(class_names, metrics['user']):
        user_md += f"| {cls} | {ua*100:.2f}% |\n"

    # ---- RETURN ----
    return {
        "table": table_md,
        "accuracy": accuracy,
        "kappa": kappa,
        "producer": metrics['producer'],
        "user": metrics['user'],
        "producer_md": producer_md,
        "user_md": user_md,
        "class_names": class_names
    }

# ---------------------------------------------------------
# UI
# ---------------------------------------------------------

st.title("Landsat Image Classification")
st.markdown("This program implements minimum distance to mean and parallelepiped classifiers on 3 band Satellite Images")
st.markdown("Use **Training** polygons to calculate class parameters. Use **Testing** polygons (Ground Truth) to calculate the Confusion Matrix.")

# --- Session State Setup ---
if "training_data" not in st.session_state:
    st.session_state.training_data = {}
if "test_data" not in st.session_state:
    st.session_state.test_data = {}
if "test_masks" not in st.session_state:
    st.session_state.test_masks = {}
if "img_np" not in st.session_state:
    st.session_state.img_np = None
if "mdm_results" not in st.session_state:
    st.session_state.mdm_results = None
if "para_results" not in st.session_state:
    st.session_state.para_results = None

# ---------------------------------------------------------
# Image Upload - 3 Landsat Bands
# ---------------------------------------------------------
st.subheader("Upload")
st.markdown("Upload three separate single-band TIFF files (e.g., Bands 5, 6, 7 for RGB composite)")

uploaded_bands = st.file_uploader(
    "Upload three single-band TIFF files (order: Red, Green, Blue)",
    accept_multiple_files=True,
    type=["tif", "tiff"],
    help="Select 3 TIFF files. They will be stacked as RGB for visualization and classification."
)

if uploaded_bands and len(uploaded_bands) >= 3:
    try:
        # Read the three bands using tifffile
        bands = []
        band_previews = []
        
        for i, band_file in enumerate(uploaded_bands[:3]):
            # Read TIFF using tifffile
            band_data = tifffile.imread(band_file)
            bands.append(band_data.astype(np.float32))
            
            # Create preview using imageio
            # Normalize for preview
            band_normalized = band_data.astype(np.float32)
            bmin, bmax = np.nanmin(band_normalized), np.nanmax(band_normalized)
            if bmax > bmin:
                band_normalized = ((band_normalized - bmin) / (bmax - bmin) * 255.0).astype(np.uint8)
            else:
                band_normalized = np.clip(band_normalized, 0, 255).astype(np.uint8)
            band_previews.append(band_normalized)
        
        # Check if all bands have the same shape
        shapes = [b.shape for b in bands]
        if not all(s == shapes[0] for s in shapes):
            st.error("Uploaded bands have differing shapes. Ensure all three bands are aligned and same size.")
        else:
            # Stack bands and normalize each to 0-255 for display
            scaled_bands = []
            for b in bands:
                bmin, bmax = np.nanmin(b), np.nanmax(b)
                if bmax > bmin:
                    b8 = ((b - bmin) / (bmax - bmin) * 255.0).astype(np.uint8)
                else:
                    b8 = np.clip(b, 0, 255).astype(np.uint8)
                scaled_bands.append(b8)
            
            # Stack as RGB (R, G, B)
            img_np = np.dstack([scaled_bands[0], scaled_bands[1], scaled_bands[2]])
            st.session_state.img_np = img_np
            h, w, _ = img_np.shape
            
            # Show band previews
            st.subheader("Band Previews")
            preview_cols = st.columns(3)
            band_names = ["Red Band", "Green Band", "Blue Band"]
            for i, (col, preview, name) in enumerate(zip(preview_cols, band_previews, band_names)):
                with col:
                    st.markdown(f"**{name}**")
                    st.image(preview, width=300, clamp=True)
                    st.caption(f"File: {uploaded_bands[i].name}")
            
            st.subheader("Stacked RGB Image")
            st.image(img_np, width=600, clamp=True)
            
    except Exception as e:
        st.error(f"Failed to load TIFF bands: {e}")
        st.session_state.img_np = None
elif uploaded_bands and len(uploaded_bands) < 3:
    st.warning("Please upload at least 3 TIFF files (one for each band: Red, Green, Blue).")

# Only proceed if image is loaded
if st.session_state.img_np is not None:
    img_np = st.session_state.img_np
    h, w, _ = img_np.shape
    img_pil = Image.fromarray(img_np)

    # ---------------------------------------------------------
    # Layout: Drawing Canvas and Data Summary side by side
    # ---------------------------------------------------------
    st.markdown("---")
    st.subheader("Draw Polygons")
    
    canvas_col, summary_col = st.columns([2, 1])
    
    with canvas_col:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            draw_mode = st.radio("Drawing Mode", ["Training", "Testing/Evaluation"], index=0)

        with col2:
            class_name = st.text_input("Class name", value="Forest")
        
        # Smaller canvas
        canvas_height = min(400, h)
        canvas_width = min(600, w)
        canvas_img = img_pil.resize((canvas_width, canvas_height), Image.Resampling.LANCZOS)
        
        canvas = st_canvas(
            fill_color="rgba(0,255,0,0.3)" if draw_mode == "Training" else "rgba(255,0,0,0.3)",
            stroke_width=2,
            stroke_color="#00FF00" if draw_mode == "Training" else "#FF0000",
            background_image=canvas_img,
            height=canvas_height,
            width=canvas_width,
            drawing_mode="polygon",
            key="canvas",
        )
        
        # Scale factors to map canvas coordinates to original image
        scale_x = w / canvas_width
        scale_y = h / canvas_height

        if st.button(f"Add polygon to **{draw_mode}** set"):
            try:
                objects = canvas.json_data.get("objects", [])
                if len(objects) == 0:
                    st.error("No polygon drawn.")
                else:
                    obj = objects[-1]
                    poly_points = get_polygon_points(obj)
                    # Scale points from canvas to original image coordinates
                    poly_points_orig = [{"x": p["x"] * scale_x, "y": p["y"] * scale_y} for p in poly_points]
                    
                    if len(poly_points_orig) < 4:
                        st.error("Polygon too small or not closed. Draw a bigger shape.")
                    else:
                        mask = polygon_to_mask(poly_points_orig, img_np.shape)
                        pixels = extract_pixels(img_np, mask)

                        if pixels.size == 0:
                            st.warning("Polygon captured no pixels. Try larger region.")
                        elif draw_mode == "Training":
                            st.session_state.training_data.setdefault(class_name, []).append(pixels)
                            st.success(f"Added {pixels.shape[0]} pixels to **Training** class '{class_name}'.")
                            st.rerun()
                        else: # Testing mode
                            st.session_state.test_data.setdefault(class_name, []).append(pixels)
                            st.session_state.test_masks.setdefault(class_name, []).append(mask) 
                            st.success(f"Added {pixels.shape[0]} pixels to **Testing** class '{class_name}'.")
                            st.rerun()

            except Exception as e:
                st.error(f"Polygon processing failed: {e}")

        if st.button("Clear all data (Training and Testing)"):
            st.session_state.training_data = {}
            st.session_state.test_data = {}
            st.session_state.test_masks = {}
            st.session_state.mdm_results = None
            st.session_state.para_results = None
            st.success("All data cleared.")
            st.rerun()
    
    with summary_col:
        st.markdown("### Data Summary")
        
        # Training Summary Table
        if len(st.session_state.training_data) > 0:
            total_train = sum([p.shape[0] for pix_list in st.session_state.training_data.values() for p in pix_list])
            train_header = ["Class", "Pixels"]
            train_table = "| " + " | ".join(train_header) + " |\n"
            train_table += "| " + " | ".join(["---"] * len(train_header)) + " |\n"
            for cls, pix_list in st.session_state.training_data.items():
                total = sum([p.shape[0] for p in pix_list])
                train_table += f"| {cls} (Train) | {total} |\n"
            train_table += f"| **Total Training** | **{total_train}** |\n"
            st.markdown(train_table)
        else:
            st.write("No training data yet.")
        
        st.markdown("---")
        
        # Testing Summary Table
        if len(st.session_state.test_data) > 0:
            total_test = sum([p.shape[0] for pix_list in st.session_state.test_data.values() for p in pix_list])
            test_header = ["Class", "Pixels"]
            test_table = "| " + " | ".join(test_header) + " |\n"
            test_table += "| " + " | ".join(["---"] * len(test_header)) + " |\n"
            for cls, pix_list in st.session_state.test_data.items():
                total = sum([p.shape[0] for p in pix_list])
                test_table += f"| {cls} (Test) | {total} |\n"
            test_table += f"| **Total Testing** | **{total_test}** |\n"
            st.markdown(test_table)
        else:
            st.write("No testing data yet.")
        
        # Class Statistics
        stats = compute_stats(st.session_state.training_data)
        if len(stats) > 0:
            st.markdown("---")
            st.markdown("### Class Statistics")
            
            st.markdown("#### MDM: Mean Vectors")
            mean_table = "| Class | Mean (R) | Mean (G) | Mean (B) | Pixels |\n"
            mean_table += "| --- | --- | --- | --- | --- |\n"
            for cls, stt in stats.items():
                mean = stt['mean']
                mean_table += f"| **{cls}** | {mean[0]:.2f} | {mean[1]:.2f} | {mean[2]:.2f} | {stt['count']} |\n"
            st.markdown(mean_table)
            
            st.markdown("#### Parallelepiped: Ranges")
            range_table = "| Class | Min (R,G,B) | Max (R,G,B) |\n"
            range_table += "| --- | --- | --- |\n"
            for cls, stt in stats.items():
                min_vals = stt['min']
                max_vals = stt['max']
                range_table += f"| **{cls}** | ({min_vals[0]:.1f},{min_vals[1]:.1f},{min_vals[2]:.1f}) | ({max_vals[0]:.1f},{max_vals[1]:.1f},{max_vals[2]:.1f}) |\n"
            st.markdown(range_table)
    
    st.markdown("---")
    
    # ---------------------------------------------------------
    # Classification and Evaluation
    # ---------------------------------------------------------
    stats = compute_stats(st.session_state.training_data)
    
    if len(stats) > 0:
        st.subheader("Classification and Evaluation")
        st.markdown("💡 **Add more training polygons and re-run to see accuracy improve!**")
        
        # Single button to run both classifiers
        if st.button("🚀 Run Both Classifiers (MDM + Parallelepiped)"):
            with st.spinner("Running classifiers..."):
                # MDM Classification
                labels_mdm, class_order = mdm_classify(img_np, stats)
                vis_mdm = labels_to_rgb(labels_mdm, class_order)
                
                # Parallelepiped Classification
                labels_para, class_order_para = parallelepiped_classify(img_np, stats)
                vis_para = labels_to_rgb(labels_para, class_order_para)
                
                # Store results
                st.session_state.mdm_results = {
                    "labels": labels_mdm,
                    "vis": vis_mdm,
                    "class_order": class_order
                }
                st.session_state.para_results = {
                    "labels": labels_para,
                    "vis": vis_para,
                    "class_order": class_order_para
                }
                st.rerun()
        
        # Display results side by side if available
        if st.session_state.mdm_results is not None and st.session_state.para_results is not None:
            # Classification maps side by side
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### MDM Classification")
                st.image(st.session_state.mdm_results["vis"], width=400)
                    # ---- MDM Legend ----
                st.markdown("**Legend:**")
                cmap = plt.get_cmap("tab10")
                colors = (cmap(np.linspace(0, 1, len(st.session_state.mdm_results['class_order'])))[:, :3] * 255).astype(int)

                for i, cls in enumerate(st.session_state.mdm_results["class_order"]):
                    r, g, b = colors[i]
                    st.markdown(
                        f"<span style='display:inline-block;width:15px;height:15px;background-color:rgb({r},{g},{b});margin-right:5px;border-radius:3px;'></span>"
                        f"**{cls}**",
                        unsafe_allow_html=True
                    )
                
            with col2:
                st.markdown("### Parallelepiped Classification")
                st.image(st.session_state.para_results["vis"], width=400)
                    # ---- Parallelepiped Legend ----
                st.markdown("**Legend:**")
                cmap = plt.get_cmap("tab10")
                colors = (cmap(np.linspace(0, 1, len(st.session_state.para_results['class_order'])))[:, :3] * 255).astype(int)

                for i, cls in enumerate(st.session_state.para_results["class_order"]):
                    r, g, b = colors[i]
                    st.markdown(
                        f"<span style='display:inline-block;width:15px;height:15px;background-color:rgb({r},{g},{b});margin-right:5px;border-radius:3px;'></span>"
                        f"**{cls}**",
                        unsafe_allow_html=True
                    )
            
            # Evaluation section - side by side
            if len(st.session_state.test_data) > 0:
                st.markdown("---")
                st.markdown("### Evaluation Results")
                
                # Calculate confusion matrices
                cm_mdm, acc_mdm = calculate_confusion_matrix(
                    st.session_state.mdm_results["labels"], 
                    st.session_state.mdm_results["class_order"]
                )
                cm_para, acc_para = calculate_confusion_matrix(
                    st.session_state.para_results["labels"], 
                    st.session_state.para_results["class_order"]
                )
                
                # Display confusion matrices side by side
                eval_col1, eval_col2 = st.columns(2)
                
                with eval_col1:
                    st.markdown("#### MDM Classifier Results")
                    results_mdm = display_confusion_matrix(cm_mdm, st.session_state.mdm_results["class_order"], acc_mdm, "MDM")
                    if results_mdm:
                        st.info(f"**Overall Accuracy:** **{results_mdm['accuracy']*100:.2f}%**")
                        st.markdown(f"**Cohen's Kappa:** **{results_mdm['kappa']:.4f}**")
                        st.markdown("**Confusion Matrix:**")
                        st.markdown(results_mdm['table'])
                        st.markdown(results_mdm['producer_md'])
                        st.markdown(results_mdm['user_md'])
                
                with eval_col2:
                    st.markdown("#### Parallelepiped Classifier Results")
                    results_para = display_confusion_matrix(cm_para, st.session_state.para_results["class_order"], acc_para, "Parallelepiped")
                    if results_para:
                        st.info(f"**Overall Accuracy:** **{results_para['accuracy']*100:.2f}%**")
                        st.markdown(f"**Cohen's Kappa:** **{results_para['kappa']:.4f}**")
                        st.markdown("**Confusion Matrix:**")
                        st.markdown(results_para['table'])
                        st.markdown(results_para['producer_md'])
                        st.markdown(results_para['user_md'])
            else:
                st.warning("Please draw **Testing/Evaluation** polygons to compute the Confusion Matrix.")

    st.markdown("---")
    st.info("💡 **Workflow:** 1) Upload 3 Landsat bands → 2) Draw training polygons → 3) Draw testing polygons → 4) Run classifiers → 5) Add MORE training polygons → 6) Run again to see improved accuracy!")

else:
    st.info("Upload three Landsat band TIFF files to begin.")
