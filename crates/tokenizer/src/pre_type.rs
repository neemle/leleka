#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PreType {
    #[default]
    Qwen35,
    Qwen4,
}

impl PreType {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "qwen35" => Some(Self::Qwen35),
            "qwen4" => Some(Self::Qwen4),
            _ => None,
        }
    }

    pub fn takes_whole_pieces(self) -> bool {
        self == Self::Qwen4
    }
}
