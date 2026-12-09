use super::Effort;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChatDialect {
    #[default]
    FlashNext,
    Qwen4,
}

impl ChatDialect {
    pub fn default_effort(self) -> Effort {
        match self {
            Self::FlashNext => Effort::XHigh,
            Self::Qwen4 => Effort::High,
        }
    }
}
