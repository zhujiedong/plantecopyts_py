library("plantecophys")

dat_aci <- read.csv('.//data/racirtest1.csv')

dat1 <- fitaci(
  dat_aci,
  varnames = list(
    ALEAF = "A",
    Tleaf = "TleafCnd",
    Ci = "Ci",
    PPFD = "Qin"
  ),
  alpha = 0.5,
  theta = 1
)

summary(dat1)
