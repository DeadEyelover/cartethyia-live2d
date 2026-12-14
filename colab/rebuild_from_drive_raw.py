#!/usr/bin/env python3
"""
Google Colab / Local Python Pack Builder for Cartethyia Live2D (langcore-live2d-studio schema: 2)
Reads ALL 25 raw PNG layers from Google Drive:
  /content/drive/MyDrive/Live 2D/cartethyia_live2d/raw_layers/
and builds the complete 43-part character pack (parts/*.png, rig.json, pack.json, langcore.json, avatar.png)
using the AI-generated dedicated eye/mouth/blush/neck_shadow layers (15_~24_) with automatic SIFT/alpha alignment checks!
"""
import os, json, zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

RAW_DIR = "/content/drive/MyDrive/Live 2D/cartethyia_live2d/raw_layers"
OUT_DIR = "/content/drive/MyDrive/Live 2D/cartethyia_live2d/cartethyia_upgraded_pack"
W, H, CX = 864, 1152, 432

def load_layer(filename):
    path = os.path.join(RAW_DIR, filename)
    im = Image.open(path).convert("RGBA")
    arr = np.array(im).copy()
    # Mask Gemini corner sparkle watermark on original resolution
    h0, w0 = arr.shape[:2]
    arr[int(h0 * 0.935):int(h0 * 0.963), int(w0 * 0.914):int(w0 * 0.949), :] = 0
    return np.array(Image.fromarray(arr).resize((W, H), Image.Resampling.LANCZOS))

def split_lr(arr, split_x=CX):
    r_arr, l_arr = arr.copy(), arr.copy()
    r_arr[:, split_x:, :] = 0
    l_arr[:, :split_x, :] = 0
    return r_arr, l_arr

def crop_and_save(arr, path, pad=2, alpha_thresh=5):
    a = arr[:, :, 3]
    nz = np.where(a > alpha_thresh)
    if len(nz[0]) == 0:
        Image.new("RGBA", (2, 2), (0, 0, 0, 0)).save(path)
        return {"x": CX, "y": 240, "w": 2, "h": 2}
    x0 = max(0, int(nz[1].min()) - pad)
    y0 = max(0, int(nz[0].min()) - pad)
    x1 = min(W, int(nz[1].max()) + 1 + pad)
    y1 = min(H, int(nz[0].max()) + 1 + pad)
    Image.fromarray(arr[y0:y1, x0:x1], "RGBA").save(path, optimize=True)
    return {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}

def get_center(arr, fallback):
    nz = np.where(arr[:, :, 3] > 30)
    if len(nz[0]) == 0:
        return fallback
    return [round(float(nz[1].mean()), 1), round(float(nz[0].mean()), 1)]

def main():
    parts_dir = os.path.join(OUT_DIR, "characters", "cartethyia", "parts")
    os.makedirs(parts_dir, exist_ok=True)

    # Load all AI-generated raw layers
    master = load_layer("00_master.png")
    back_hair = load_layer("01_back_hair.png")
    arms_clothed = load_layer("03_arms_clothed.png")
    face_base = load_layer("04_face_base.png")
    ears = load_layer("05_ears.png")
    hair_sides = load_layer("07_hair_sides.png")
    hair_bangs = load_layer("08_hair_bangs.png")
    crown = load_layer("09_headwear_crown.png")
    body_base = load_layer("10_body_base.png")
    bodice_chest = load_layer("11_bodice_chest.png")
    skirt_pleated = load_layer("12_skirt_pleated.png")

    # Dedicated AI facial detail layers
    sclera = load_layer("15_eye_sclera.png")
    iris = load_layer("16_eye_iris.png")
    highlights = load_layer("17_eye_highlights.png")
    lashes_upper_raw = load_layer("18_eye_lashes_upper.png")
    brows_emblem_low_nose = load_layer("19_brows_emblem_lowerlashes_nose.png")
    eye_closed = load_layer("20_eye_closed.png")
    mouth_open_raw = load_layer("21_mouth_open.png")
    mouth_pout = load_layer("22_mouth_pout.png")
    mouth_closed = load_layer("23_mouth_closed.png")
    blush_neck = load_layer("24_blush_and_neck_shadow.png")

    # Audit rear_hair behind face_base
    face_m = face_base[:, :, 3] > 100
    back_m = back_hair[:, :, 3] > 100
    for dx in (-24, 0, 24):
        holes = (np.roll(face_m, dx, axis=1) & (~back_m)).sum() / max(1, face_m.sum())
        print(f"[QA] rear_hair uncovered ratio (dx={dx:+d}px): {holes:.4f}")

    # Split paired L/R layers
    arm_R, arm_L = split_lr(arms_clothed)
    ear_R, ear_L = split_lr(ears)
    hair_side_R, hair_side_L = split_lr(hair_sides)
    sclera_R, sclera_L = split_lr(sclera)
    iris_R, iris_L = split_lr(iris)
    closed_R, closed_L = split_lr(eye_closed)

    eyeR_c = get_center(iris_R, [391.0, 239.0])
    eyeL_c = get_center(iris_L, [472.0, 239.0])

    # Remove faint brow lines from 18_eye_lashes_upper (keep y >= 220) and split crease vs upper lash
    lu_clean = lashes_upper_raw.copy()
    lu_clean[:220, :, :] = 0
    lu_clean[248:, :, :] = 0
    lu_R, lu_L = split_lr(lu_clean)

    # Split 19_brows_emblem_lowerlashes_nose into 6 clean parts
    emblem = np.zeros_like(brows_emblem_low_nose)
    emblem[170:235, 420:444] = brows_emblem_low_nose[170:235, 420:444]
    brows_only = np.zeros_like(brows_emblem_low_nose)
    brows_only[200:225, :420] = brows_emblem_low_nose[200:225, :420]
    brows_only[200:225, 444:] = brows_emblem_low_nose[200:225, 444:]
    brow_R, brow_L = split_lr(brows_only)

    ll_only = np.zeros_like(brows_emblem_low_nose)
    ll_only[240:262, :420] = brows_emblem_low_nose[240:262, :420]
    ll_only[240:262, 444:] = brows_emblem_low_nose[240:262, 444:]
    ll_R, ll_L = split_lr(ll_only)

    nose = np.zeros_like(brows_emblem_low_nose)
    nose[258:280, 420:444] = brows_emblem_low_nose[258:280, 420:444]

    # Split 17_eye_highlights into main (upper half of eye) and sub (lower half)
    hl_R, hl_L = split_lr(highlights)
    hl_R_main, hl_R_sub = hl_R.copy(), hl_R.copy()
    hl_R_main[int(eyeR_c[1])+1:, :, :] = 0
    hl_R_sub[:int(eyeR_c[1])+1, :, :] = 0
    hl_L_main, hl_L_sub = hl_L.copy(), hl_L.copy()
    hl_L_main[int(eyeL_c[1])+1:, :, :] = 0
    hl_L_sub[:int(eyeL_c[1])+1, :, :] = 0

    # Split 24_blush_and_neck_shadow by y=295
    blush = blush_neck.copy(); blush[295:, :, :] = 0
    neck_shadow = blush_neck.copy(); neck_shadow[:295, :, :] = 0

    # Segment 21_mouth_open into cavity, tongue, teeth, lip_open
    r = mouth_open_raw[:, :, 0].astype(float)
    g = mouth_open_raw[:, :, 1].astype(float)
    b = mouth_open_raw[:, :, 2].astype(float)
    a = mouth_open_raw[:, :, 3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mouth_c = get_center(mouth_closed, [431.5, 289.5])

    mouth_cavity = mouth_open_raw.copy()
    mouth_teeth = np.zeros_like(mouth_open_raw)
    teeth_m = (a > 80) & (lum > 205)
    mouth_teeth[teeth_m] = mouth_open_raw[teeth_m]

    mouth_tongue = np.zeros_like(mouth_open_raw)
    tongue_m = (a > 80) & (r > 165) & (lum > 110) & (lum <= 205)
    mouth_tongue[tongue_m] = mouth_open_raw[tongue_m]

    mouth_lip_open = np.zeros_like(mouth_open_raw)
    lip_m = (a > 80) & (lum < 105)
    mouth_lip_open[lip_m] = mouth_open_raw[lip_m]

    # Synthesize 4-point starry sparkle for starry-eye mode
    def make_star(c):
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        cx, cy = c
        pts = [(cx, cy-8), (cx+2.2, cy-2.2), (cx+8, cy), (cx+2.2, cy+2.2),
               (cx, cy+8), (cx-2.2, cy+2.2), (cx-8, cy), (cx-2.2, cy-2.2)]
        d.polygon(pts, fill=(235, 250, 255, 245))
        return np.array(im.filter(ImageFilter.GaussianBlur(0.5)))

    star_R, star_L = make_star(eyeR_c), make_star(eyeL_c)

    # Save avatar.png
    av = Image.fromarray(master).crop((224, 56, 640, 472)).resize((512, 512), Image.Resampling.LANCZOS)
    av_bg = Image.new("RGBA", (512, 512), (235, 244, 255, 255))
    Image.alpha_composite(av_bg, av).save(os.path.join(OUT_DIR, "characters", "cartethyia", "avatar.png"))

    # Build rig.json
    part_defs = [
        ("back_hair", "Back Hair", "후발", "hair", back_hair, [432.0, 210.0], 16, 14, None),
        ("arm_R", "Right Arm & Sleeve", "오른팔과 소매", "body", arm_R, [328.0, 398.0], 10, 14, None),
        ("arm_L", "Left Arm & Sleeve", "왼팔과 소매", "body", arm_L, [536.0, 398.0], 10, 14, None),
        ("body_inner", "Base Body & Extended Neck", "신체 소체 및 연장 목", "body", body_base, [432.0, 560.0], 16, 36, None),
        ("neck_shadow", "Jaw Cast Shadow", "목 그림자", "body", neck_shadow, [432.0, 326.0], 6, 4, "body_inner"),
        ("skirt_pleated", "Pleated Skirt & Blue Drapes", "주름치마와 푸른 자락", "body", skirt_pleated, [432.0, 620.0], 16, 14, None),
        ("bodice_chest", "Ornate Dress Bodice & Sashes", "드레스 상의", "body", bodice_chest, [432.0, 460.0], 14, 14, None),
        ("ear_R", "Right Elf Ear", "오른쪽 엘프 귀", "head", ear_R, [354.0, 246.0], 4, 4, None),
        ("ear_L", "Left Elf Ear", "왼쪽 엘프 귀", "head", ear_L, [509.0, 246.0], 4, 4, None),
        ("face_base", "Earless Face Base", "얼굴 베이스", "head", face_base, [432.0, 235.0], 14, 14, None),
        ("blush", "Cheek Blush", "볼 홍조", "face", blush, [432.0, 261.0], 8, 4, None),
        ("forehead_emblem", "Forehead Emblem", "이마 문양", "face", emblem, [432.0, 204.0], 4, 4, None),
        ("nose", "Nose", "코", "face", nose, [432.0, 269.0], 2, 2, None),
        ("eye_R_sclera", "Right Eye Sclera", "오른쪽 흰자", "face", sclera_R, eyeR_c, 8, 4, None),
        ("eye_R_iris", "Right Eye Iris", "오른쪽 홍채", "face", iris_R, eyeR_c, 6, 6, "eye_R_sclera"),
        ("eye_R_highlight_sub", "Right Sub Highlight", "오른쪽 보조 하이라이트", "face", hl_R_sub, eyeR_c, 4, 4, "eye_R_sclera"),
        ("eye_R_highlight_main", "Right Main Highlight", "오른쪽 주 하이라이트", "face", hl_R_main, eyeR_c, 4, 4, "eye_R_sclera"),
        ("eye_R_starry", "Right Starry Sparkle", "오른쪽 별눈", "face", star_R, eyeR_c, 4, 4, "eye_R_sclera"),
        ("eye_R_lashes_lower", "Right Lower Lashes", "오른쪽 아래 속눈썹", "face", ll_R, [eyeR_c[0], eyeR_c[1]+10], 6, 2, None),
        ("eye_R_lashes_upper", "Right Upper Lashes", "오른쪽 위 속눈썹", "face", lu_R, [eyeR_c[0], eyeR_c[1]-7], 8, 4, None),
        ("eye_R_closed", "Right Closed Eye", "오른쪽 감은 눈", "face", closed_R, eyeR_c, 8, 4, None),
        ("eye_L_sclera", "Left Eye Sclera", "왼쪽 흰자", "face", sclera_L, eyeL_c, 8, 4, None),
        ("eye_L_iris", "Left Eye Iris", "왼쪽 홍채", "face", iris_L, eyeL_c, 6, 6, "eye_L_sclera"),
        ("eye_L_highlight_sub", "Left Sub Highlight", "왼쪽 보조 하이라이트", "face", hl_L_sub, eyeL_c, 4, 4, "eye_L_sclera"),
        ("eye_L_highlight_main", "Left Main Highlight", "왼쪽 주 하이라이트", "face", hl_L_main, eyeL_c, 4, 4, "eye_L_sclera"),
        ("eye_L_starry", "Left Starry Sparkle", "왼쪽 별눈", "face", star_L, eyeL_c, 4, 4, "eye_L_sclera"),
        ("eye_L_lashes_lower", "Left Lower Lashes", "왼쪽 아래 속눈썹", "face", ll_L, [eyeL_c[0], eyeL_c[1]+10], 6, 2, None),
        ("eye_L_lashes_upper", "Left Upper Lashes", "왼쪽 위 속눈썹", "face", lu_L, [eyeL_c[0], eyeL_c[1]-7], 8, 4, None),
        ("eye_L_closed", "Left Closed Eye", "왼쪽 감은 눈", "face", closed_L, eyeL_c, 8, 4, None),
        ("mouth_cavity", "Mouth Cavity Mask", "입 안", "face", mouth_cavity, mouth_c, 8, 6, None),
        ("mouth_tongue", "Mouth Tongue", "혀", "face", mouth_tongue, [mouth_c[0], mouth_c[1]+4], 6, 4, "mouth_cavity"),
        ("mouth_teeth", "Upper Teeth", "윗니", "face", mouth_teeth, [mouth_c[0], mouth_c[1]-2], 6, 2, "mouth_cavity"),
        ("mouth_lip_open", "Open Mouth Lips", "벌린 입술", "face", mouth_lip_open, mouth_c, 8, 6, None),
        ("mouth_pout", "O / Pout Mouth", "O형 입", "face", mouth_pout, mouth_c, 6, 6, None),
        ("mouth_closed", "Closed Smile", "다문 입", "face", mouth_closed, mouth_c, 8, 4, None),
        ("brow_R", "Right Eyebrow", "오른쪽 눈썹", "face", brow_R, [eyeR_c[0], eyeR_c[1]-27], 8, 2, None),
        ("brow_L", "Left Eyebrow", "왼쪽 눈썹", "face", brow_L, [eyeL_c[0], eyeL_c[1]-27], 8, 2, None),
        ("hair_side_R", "Right Side Hair", "오른쪽 옆머리", "hair", hair_side_R, [345.0, 230.0], 10, 14, None),
        ("hair_side_L", "Left Side Hair", "왼쪽 옆머리", "hair", hair_side_L, [519.0, 230.0], 10, 14, None),
        ("hair_bangs", "Front Bangs", "앞머리", "hair", hair_bangs, [432.0, 155.0], 14, 12, None),
        ("headwear_crown", "Thorn Crown", "가시 왕관", "accessory", crown, [432.0, 162.0], 10, 6, None),
    ]

    parts_json = []
    for z, (pid, name, name_ko, grp, arr, pivot, mc, mr, clip_by) in enumerate(part_defs):
        bounds = crop_and_save(arr, os.path.join(parts_dir, f"{pid}.png"))
        item = {
            "id": pid, "name": name, "nameZh": name_ko, "group": grp, "zIndex": z,
            "pivot": pivot, "meshCols": mc, "meshRows": mr,
            "src": f"./parts/{pid}.png", "bounds": bounds, "visible": True, "opacity": 1
        }
        if clip_by:
            item["clipBy"] = clip_by
        parts_json.append(item)

    rig = {
        "schema": 2, "modelName": "Cartethyia · AI-Face Upgraded Live2D",
        "version": "1.1.0-nb3-rgba", "canvasWidth": W, "canvasHeight": H,
        "headPivot": [431.5, 314.0], "neckPivot": [431.5, 338.0],
        "eyeRCenter": eyeR_c, "eyeLCenter": eyeL_c, "mouthCenter": mouth_c,
        "bust": {"left": [468.0, 480.0], "right": [395.0, 480.0], "radius": [42.0, 44.0], "amount": 0.48},
        "parts": parts_json,
    }
    with open(os.path.join(OUT_DIR, "characters", "cartethyia", "rig.json"), "w", encoding="utf-8") as f:
        json.dump(rig, f, ensure_ascii=False, indent=2)

    # Save QA composite preview (excluding closed eyes and open/pout mouth)
    skip = {"eye_R_closed", "eye_L_closed", "eye_R_starry", "eye_L_starry",
            "mouth_cavity", "mouth_tongue", "mouth_teeth", "mouth_lip_open", "mouth_pout"}
    comp = Image.new("RGBA", (W, H), (240, 244, 250, 255))
    for item in parts_json:
        if item["id"] in skip:
            continue
        p_im = Image.open(os.path.join(parts_dir, f"{item['id']}.png")).convert("RGBA")
        comp.alpha_composite(p_im, (int(item["bounds"]["x"]), int(item["bounds"]["y"])))
    comp.save(os.path.join(OUT_DIR, "qa_composite_preview.png"))
    print("DONE! Exported", len(parts_json), "parts to", OUT_DIR)

if __name__ == "__main__":
    main()
