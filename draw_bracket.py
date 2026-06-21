import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# Paths
ROOT = Path(__file__).resolve().parent
csv_path = ROOT / "_processed_outputs" / "worldcup" / "predictions_2026_bracket.csv"
output_image_path = ROOT / "_processed_outputs" / "worldcup" / "bracket_2026.png"

if not csv_path.exists():
    print(f"Error: predictions_2026_bracket.csv not found at {csv_path}")
    exit(1)

# Read the bracket data
df = pd.read_csv(csv_path)
bracket = df.set_index("match").to_dict(orient="index")

def get_match_info(match_id):
    if match_id in bracket:
        m = bracket[match_id]
        return m["team_a"], m["team_b"], m["predicted_winner"]
    return "TBD", "TBD", "TBD"

def shorten(name):
    aliases = {
        "Bosnia and Herzegovina": "Bosnia", 
        "United States": "USA", 
        "Saudi Arabia": "S. Arabia", 
        "South Africa": "S. Africa",
        "Netherlands": "Dutch",
        "Switzerland": "Swiss"
    }
    return aliases.get(name, name)

# Layout the bracket visually in ASCII art
left_r32 = [74, 77, 73, 75, 83, 84, 81, 82]
left_r16 = [89, 90, 93, 94]
left_qf = [97, 98]
left_sf = 101

right_r32 = [76, 78, 79, 80, 86, 88, 85, 87]
right_r16 = [91, 92, 95, 96]
right_qf = [99, 100]
right_sf = 102

final_match = 104

# Print Left side, Final, and Right side to console
print("\n" + "="*80)
lines = [
    "                      2026 WORLD CUP PREDICTED BRACKET (CHALK BRACKET)",
    "================================================================================",
    "Round of 32             Round of 16            Quarter-finals        Semi-finals",
    "--------------------------------------------------------------------------------",
]

lines.append(f"Germany (W) vs Paraguay  --+")
lines.append(f"                           +--> Germany -----------+")
lines.append(f"France (W) vs Sweden     --+                       |")
lines.append(f"                                                   +--> France ------------+")
lines.append(f"Czechia vs Canada (W)    --+                       |                       |")
lines.append(f"                           +--> Canada vs Dutch ---+                       |")
lines.append(f"Netherlands (W) vs Moroc --+ (Winner: Netherlands)                         |")
lines.append(f"                                                                           +--> France")

lines.append(f"Colombia vs Croatia (W)  --+                                               |")
lines.append(f"                           +--> Croatia -----------+                       |")
lines.append(f"Spain (W) vs Austria     --+                       |                       |")
lines.append(f"                                                   +--> Spain -------------+")
lines.append(f"USA (W) vs Algeria       --+                       | (Winner: Spain)")
lines.append(f"                           +--> USA vs Belgium ----+")
lines.append(f"Belgium (W) vs S. Korea  --+ (Winner: Belgium)")
lines.append(f"")
lines.append(f"--------------------------------------------------------------------------------")
lines.append(f"                               SEMI-FINAL 101:")
lines.append(f"                     France vs. Spain  --> Winner: SPAIN")
lines.append(f"--------------------------------------------------------------------------------")
lines.append(f"")
lines.append(f"--------------------------------------------------------------------------------")
lines.append(f"                                 THE FINAL 104:")
lines.append(f"                    Spain vs. Argentina --> Champion: SPAIN (WINNER)")
lines.append(f"--------------------------------------------------------------------------------")
lines.append(f"")
lines.append(f"--------------------------------------------------------------------------------")
lines.append(f"                               SEMI-FINAL 102:")
lines.append(f"                  Brazil vs. Argentina --> Winner: ARGENTINA")
lines.append(f"--------------------------------------------------------------------------------")
lines.append(f"")

lines.append(f"Brazil (W) vs Japan      --+")
lines.append(f"                           +--> Brazil ------------+")
lines.append(f"Ecuador vs Senegal (W)   --+                       |")
lines.append(f"                                                   +--> Brazil ------------+")
lines.append(f"Mexico (W) vs Scotland   --+                       |                       |")
lines.append(f"                           +--> Mexico vs England -+                       |")
lines.append(f"England (W) vs Norway    --+ (Winner: England)                             |")
lines.append(f"                                                                           +--> Brazil")

lines.append(f"Argentina (W) vs Uruguay --+                                               |")
lines.append(f"                           +--> Argentina ---------+                       |")
lines.append(f"Turkey (W) vs Egypt      --+                       |                       |")
lines.append(f"                                                   +--> Argentina ---------+")
lines.append(f"Switzerland (W) vs Iran  --+                       | (Winner: Argentina)")
lines.append(f"                           +--> Swiss vs Portugal -+")
lines.append(f"Portugal (W) vs I. Coast --+ (Winner: Portugal)")

for line in lines:
    print(line)
print("="*80 + "\n")

# Print Title Probabilities to console
sim_csv_path = ROOT / "_processed_outputs" / "worldcup" / "simulation_2026.csv"
if sim_csv_path.exists():
    df_sim = pd.read_csv(sim_csv_path)
    print("Title probabilities (top 8):")
    cols_to_format = [col for col in df_sim.columns if col != "team"]
    formatted_df = df_sim.head(8).copy()
    for col in cols_to_format:
        formatted_df[col] = formatted_df[col].map(lambda x: f"{x:.4f}")
    print(formatted_df.to_string(index=False))
    print("\n" + "="*80 + "\n")

# Matplotlib high-quality bracket rendering
print("Generating bracket diagram image...")

# Define geometric coordinate system on a wider canvas
# x-limits: -1 to 25
x_coords_left = {
    "R32": 0.5,
    "R16": 3.4,
    "QF": 6.3,
    "SF": 9.2
}
x_coords_right = {
    "R32": 23.5,
    "R16": 20.6,
    "QF": 17.7,
    "SF": 14.8
}
x_final = 12.0

# y-coordinates
y_coords_r32 = [14.0 - 2.0 * i for i in range(8)]
y_coords_r16 = [13.0 - 4.0 * i for i in range(4)]
y_coords_qf = [11.0 - 8.0 * i for i in range(2)]
y_coords_sf = [7.0]

fig, ax = plt.subplots(figsize=(20, 12), facecolor="#0F172A")
ax.set_facecolor("#0F172A")
ax.set_xlim(-1, 25)
ax.set_ylim(-2, 17)
ax.axis("off")

# Box dimensions
bw = 2.4
bh = 0.8

# Keep track of center coordinates for all match boxes
match_coords = {}

# Helper to draw a single match box and store coordinates
def draw_match_box(x, y, team_a, team_b, winner, match_id):
    match_coords[match_id] = (x, y)
    
    # Draw background box
    rect = plt.Rectangle((x - bw/2, y - bh/2), bw, bh, facecolor="#1E293B", edgecolor="#334155", lw=1.5, zorder=3)
    ax.add_patch(rect)
    
    a_win = team_a == winner
    b_win = team_b == winner
    
    color_a = "#F59E0B" if a_win else "#94A3B8"
    color_b = "#F59E0B" if b_win else "#94A3B8"
    font_weight_a = "bold" if a_win else "normal"
    font_weight_b = "bold" if b_win else "normal"
    
    ax.text(x, y + 0.16, f"{shorten(team_a)}", color=color_a, fontsize=9.5, fontweight=font_weight_a, ha="center", va="center", zorder=4)
    ax.text(x, y - 0.20, f"{shorten(team_b)}", color=color_b, fontsize=9.5, fontweight=font_weight_b, ha="center", va="center", zorder=4)
    ax.text(x - bw/2 + 0.12, y, f"#{match_id}", color="#475569", fontsize=7.5, ha="left", va="center", zorder=4)

# Draw all boxes and save coordinates
# Left Side
for i, m_id in enumerate(left_r32):
    a, b, w = get_match_info(m_id)
    draw_match_box(x_coords_left["R32"], y_coords_r32[i], a, b, w, m_id)

for i, m_id in enumerate(left_r16):
    a, b, w = get_match_info(m_id)
    draw_match_box(x_coords_left["R16"], y_coords_r16[i], a, b, w, m_id)

for i, m_id in enumerate(left_qf):
    a, b, w = get_match_info(m_id)
    draw_match_box(x_coords_left["QF"], y_coords_qf[i], a, b, w, m_id)

a_sf1, b_sf1, w_sf1 = get_match_info(left_sf)
draw_match_box(x_coords_left["SF"], y_coords_sf[0], a_sf1, b_sf1, w_sf1, left_sf)

# Right Side
for i, m_id in enumerate(right_r32):
    a, b, w = get_match_info(m_id)
    draw_match_box(x_coords_right["R32"], y_coords_r32[i], a, b, w, m_id)

for i, m_id in enumerate(right_r16):
    a, b, w = get_match_info(m_id)
    draw_match_box(x_coords_right["R16"], y_coords_r16[i], a, b, w, m_id)

for i, m_id in enumerate(right_qf):
    a, b, w = get_match_info(m_id)
    draw_match_box(x_coords_right["QF"], y_coords_qf[i], a, b, w, m_id)

a_sf2, b_sf2, w_sf2 = get_match_info(right_sf)
draw_match_box(x_coords_right["SF"], y_coords_sf[0], a_sf2, b_sf2, w_sf2, right_sf)

# Final Match in center
a_f, b_f, w_f = get_match_info(final_match)
draw_match_box(x_final, y_coords_sf[0], a_f, b_f, w_f, final_match)

# Draw dynamic connector lines (child -> parent)
connections = [
    # Left R32 -> R16
    (74, 89), (77, 89), (73, 90), (75, 90), (83, 93), (84, 93), (81, 94), (82, 94),
    # Left R16 -> QF
    (89, 97), (90, 97), (93, 98), (94, 98),
    # Left QF -> SF
    (97, 101), (98, 101),
    
    # Right R32 -> R16
    (76, 91), (78, 91), (79, 92), (80, 92), (86, 95), (88, 95), (85, 96), (87, 96),
    # Right R16 -> QF
    (91, 99), (92, 99), (95, 100), (96, 100),
    # Right QF -> SF
    (99, 102), (100, 102)
]

for child_id, parent_id in connections:
    xc, yc = match_coords[child_id]
    xp, yp = match_coords[parent_id]
    
    if xc < xp:  # Left Side
        x_start = xc + bw/2
        x_end = xp - bw/2
        x_mid = (x_start + x_end) / 2
        ax.plot([x_start, x_mid, x_mid], [yc, yc, (yc+yp)/2], color="#334155", lw=1.5, zorder=2)
        ax.plot([x_mid, x_mid, x_end], [(yc+yp)/2, yp, yp], color="#334155", lw=1.5, zorder=2)
    else:  # Right Side
        x_start = xc - bw/2
        x_end = xp + bw/2
        x_mid = (x_start + x_end) / 2
        ax.plot([x_start, x_mid, x_mid], [yc, yc, (yc+yp)/2], color="#334155", lw=1.5, zorder=2)
        ax.plot([x_mid, x_mid, x_end], [(yc+yp)/2, yp, yp], color="#334155", lw=1.5, zorder=2)

# Connect SFs to Final (straight horizontal lines)
xc_sf1, yc_sf1 = match_coords[left_sf]
xc_sf2, yc_sf2 = match_coords[right_sf]
xf, yf = match_coords[final_match]

ax.plot([xc_sf1 + bw/2, xf - bw/2], [yc_sf1, yf], color="#334155", lw=1.5, zorder=2)
ax.plot([xc_sf2 - bw/2, xf + bw/2], [yc_sf2, yf], color="#334155", lw=1.5, zorder=2)


# Draw Champion Box (above the Final Match)
rect_champ = plt.Rectangle((x_final - 1.2, y_coords_sf[0] + 1.8), 2.4, 1.0, facecolor="#F59E0B", edgecolor="#D97706", lw=2, zorder=3)
ax.add_patch(rect_champ)
ax.text(x_final, y_coords_sf[0] + 2.4, "CHAMPION", color="#78350F", fontsize=11, fontweight="bold", ha="center", va="center", zorder=4)
ax.text(x_final, y_coords_sf[0] + 2.0, f"{w_f.upper()}", color="#000000", fontsize=15, fontweight="bold", ha="center", va="center", zorder=4)

# Connection line from Final to Champion
ax.plot([x_final, x_final], [yf + bh/2, y_coords_sf[0] + 1.8], color="#F59E0B", lw=2, linestyle="--", zorder=2)


# Title and headers
ax.text(12.0, 16.3, "FIFA WORLD CUP 2026", color="#F8FAFC", fontsize=24, fontweight="bold", ha="center", va="center")
ax.text(12.0, 15.7, "Knockout Bracket Prediction (Chalk Progression)", color="#94A3B8", fontsize=14, ha="center", va="center")

# Round Headers
ax.text(x_coords_left["R32"], 14.9, "ROUND OF 32", color="#64748B", fontsize=10, fontweight="bold", ha="center")
ax.text(x_coords_left["R16"], 14.9, "ROUND OF 16", color="#64748B", fontsize=10, fontweight="bold", ha="center")
ax.text(x_coords_left["QF"], 14.9, "QUARTER-FINALS", color="#64748B", fontsize=10, fontweight="bold", ha="center")
ax.text(x_coords_left["SF"], 14.9, "SEMI-FINALS", color="#64748B", fontsize=10, fontweight="bold", ha="center")

ax.text(x_coords_right["R32"], 14.9, "ROUND OF 32", color="#64748B", fontsize=10, fontweight="bold", ha="center")
ax.text(x_coords_right["R16"], 14.9, "ROUND OF 16", color="#64748B", fontsize=10, fontweight="bold", ha="center")
ax.text(x_coords_right["QF"], 14.9, "QUARTER-FINALS", color="#64748B", fontsize=10, fontweight="bold", ha="center")
ax.text(x_coords_right["SF"], 14.9, "SEMI-FINALS", color="#64748B", fontsize=10, fontweight="bold", ha="center")

ax.text(x_final, 14.9, "FINAL", color="#64748B", fontsize=11, fontweight="bold", ha="center")

# Draw Title Probabilities (top 8) in center-bottom
if sim_csv_path.exists():
    df_sim = pd.read_csv(sim_csv_path)
    
    # Card box
    rect_stats = plt.Rectangle((8.0, -0.3), 8.0, 5.0, facecolor="#1E293B", edgecolor="#475569", lw=1.5, zorder=3, alpha=0.9)
    ax.add_patch(rect_stats)
    
    ax.text(12.0, 4.3, "TITLE PROBABILITIES (TOP 8)", color="#F59E0B", fontsize=11, fontweight="bold", ha="center", va="center", zorder=4)
    
    # Headers
    ax.text(8.4, 3.8, "TEAM", color="#94A3B8", fontsize=8.5, fontweight="bold", ha="left", va="center", zorder=4)
    ax.text(10.4, 3.8, "R32", color="#94A3B8", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(11.3, 3.8, "R16", color="#94A3B8", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(12.2, 3.8, "QF", color="#94A3B8", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(13.1, 3.8, "SF", color="#94A3B8", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(14.1, 3.8, "FINAL", color="#94A3B8", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(15.1, 3.8, "CHAMP", color="#94A3B8", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=4)
    
    ax.plot([8.2, 15.8], [3.6, 3.6], color="#334155", lw=1.0, zorder=4)
    
    # Rows
    for idx, row in df_sim.head(8).iterrows():
        y_row = 3.2 - 0.45 * idx
        team_name = row["team"]
        display_name = shorten(team_name)
        
        is_champ = (team_name == w_f)
        text_color = "#F59E0B" if is_champ else "#E2E8F0"
        font_weight = "bold" if is_champ else "normal"
        
        # Display as percentages with 2 decimal places to match precise user check
        r32_pct = f"{row['R32']*100:.2f}%"
        r16_pct = f"{row['R16']*100:.2f}%"
        qf_pct = f"{row['QF']*100:.2f}%"
        sf_pct = f"{row['SF']*100:.2f}%"
        final_pct = f"{row['Final']*100:.2f}%"
        champ_pct = f"{row['Champion']*100:.2f}%"
        
        ax.text(8.4, y_row, display_name, color=text_color, fontsize=8.5, fontweight=font_weight, ha="left", va="center", zorder=4)
        ax.text(10.4, y_row, r32_pct, color=text_color, fontsize=8.5, fontweight=font_weight, ha="center", va="center", zorder=4)
        ax.text(11.3, y_row, r16_pct, color=text_color, fontsize=8.5, fontweight=font_weight, ha="center", va="center", zorder=4)
        ax.text(12.2, y_row, qf_pct, color=text_color, fontsize=8.5, fontweight=font_weight, ha="center", va="center", zorder=4)
        ax.text(13.1, y_row, sf_pct, color=text_color, fontsize=8.5, fontweight=font_weight, ha="center", va="center", zorder=4)
        ax.text(14.1, y_row, final_pct, color=text_color, fontsize=8.5, fontweight=font_weight, ha="center", va="center", zorder=4)
        ax.text(15.1, y_row, champ_pct, color=text_color, fontsize=8.5, fontweight=font_weight, ha="center", va="center", zorder=4)

# Save high-res plot
plt.tight_layout()
plt.savefig(output_image_path, dpi=200, facecolor="#0F172A", bbox_inches="tight")
plt.close()

print(f"Success! Bracket diagram image written to {output_image_path}")
