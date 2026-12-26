use eframe::egui::{self, Color32, FontData, FontDefinitions, FontFamily};
use std::fs;

/// 10 контрастних кольорів для розрізнення видів (одношарові та двошарові Elman RNN).
pub const SPECIES_PALETTE: &[Color32] = &[
    Color32::from_rgb(77, 208, 225),  // бірюзовий
    Color32::from_rgb(255, 193, 7),   // янтарний
    Color32::from_rgb(129, 199, 132), // салатовий
    Color32::from_rgb(255, 112, 67),  // кораловий
    Color32::from_rgb(179, 136, 255), // лавандовий
    Color32::from_rgb(240, 98, 146),  // рожевий
    Color32::from_rgb(100, 181, 246), // блакитний
    Color32::from_rgb(255, 238, 88),  // лимонний
    Color32::from_rgb(255, 167, 38),  // помаранчевий
    Color32::from_rgb(77, 182, 172),  // м'ятний
];

pub fn species_color(name: &str, fallback_idx: usize) -> Color32 {
    let idx = match name {
        "rnn1_200" => 0,
        "rnn1_400" => 1,
        "rnn1_600" => 2,
        "rnn1_800" => 3,
        "rnn1_1300" => 4,
        "rnn1_1900" => 5,
        "rnn2_500" => 6,
        "rnn2_800" => 7,
        "rnn2_1200" => 8,
        "rnn2_1900" => 9,
        _ => fallback_idx,
    };
    SPECIES_PALETTE[idx % SPECIES_PALETTE.len()]
}

/// Завантажує системний шрифт із підтримкою кирилиці (Windows / Linux),
/// щоб український текст не відображався квадратиками.
pub fn configure_fonts_and_style(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let candidates = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ];

    for path in candidates {
        if let Ok(bytes) = fs::read(path) {
            fonts
                .font_data
                .insert("cyrillic_ui".to_owned(), FontData::from_owned(bytes));
            if let Some(list) = fonts.families.get_mut(&FontFamily::Proportional) {
                list.insert(0, "cyrillic_ui".to_owned());
            }
            if let Some(list) = fonts.families.get_mut(&FontFamily::Monospace) {
                list.push("cyrillic_ui".to_owned());
            }
            break;
        }
    }

    ctx.set_fonts(fonts);

    let mut visuals = egui::Visuals::dark();
    visuals.window_rounding = egui::Rounding::same(6.0);
    visuals.panel_fill = Color32::from_rgb(20, 23, 29);
    visuals.extreme_bg_color = Color32::from_rgb(13, 15, 20);
    ctx.set_visuals(visuals);
}
