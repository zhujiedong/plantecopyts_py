#!/usr/bin/env Rscript
library(plantecophys)

output_dir <- "tests/data_ref"
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

# 1. Photosyn - single point
p <- Photosyn(VPD=1.5, Ca=400, PPFD=1500, Tleaf=25, g1=4, g0=0)
write.csv(p, file.path(output_dir, "photosyn_default.csv"), row.names=FALSE)
cat("1. A=", p$ALEAF, " Ci=", p$Ci, " GS=", p$GS, "\n", sep="")

# 2. Temperature correction
p1 <- Photosyn(VPD=1.5, Ca=400, Tleaf=30, g1=4, Tcorrect=TRUE)
p2 <- Photosyn(VPD=1.5, Ca=400, Tleaf=30, g1=4, Tcorrect=FALSE)
write.csv(p1, file.path(output_dir, "photosyn_tcorrect_on.csv"), row.names=FALSE)
write.csv(p2, file.path(output_dir, "photosyn_tcorrect_off.csv"), row.names=FALSE)
cat("2. Tcorrect=TRUE:", p1$ALEAF, " FALSE:", p2$ALEAF, "\n")

# 3. A-Ci curve
ci_vals <- c(50, 100, 200, 400, 600, 800)
p_ci <- Photosyn(Ci=ci_vals, Vcmax=50, Jmax=100, Rd=1.5, Tcorrect=FALSE)
write.csv(p_ci, file.path(output_dir, "photosyn_aci.csv"), row.names=FALSE)
cat("3. A=", round(p_ci$ALEAF, 4), "\n")

# 4. GS provided
p_gs <- Photosyn(g0=0.01, g1=5, VPD=1.5, Ca=400, GS=0.2)
write.csv(p_gs, file.path(output_dir, "photosyn_gs_provided.csv"), row.names=FALSE)
cat("4. A=", p_gs$ALEAF, " Ci=", p_gs$Ci, "\n")

# 5. Different gs models
p_bb <- Photosyn(VPD=1.5, Ca=400, g1=4, g0=0.01, gsmodel="BallBerry", RH=60)
write.csv(p_bb, file.path(output_dir, "photosyn_ballberry.csv"), row.names=FALSE)
cat("5a. BallBerry:", p_bb$ALEAF, p_bb$GS, "\n")
p_bl <- Photosyn(VPD=1.5, Ca=400, g1=4, g0=0.01, gsmodel="BBLeuning", D0=5)
write.csv(p_bl, file.path(output_dir, "photosyn_bleuning.csv"), row.names=FALSE)
cat("5b. BBLeuning:", p_bl$ALEAF, p_bl$GS, "\n")

# 6. Mesophyll conductance
p_gm <- Photosyn(VPD=1.5, Ca=400, g1=4, gmeso=0.15, Vcmax=40, Jmax=85)
write.csv(p_gm, file.path(output_dir, "photosyn_gmeso.csv"), row.names=FALSE)
cat("6. A=", p_gm$ALEAF, " Ci=", p_gm$Ci, " Cc=", p_gm$Cc, "\n")

# 7. Vectorized
p_vec <- Photosyn(VPD=c(1,2,3), Ca=400, g1=4)
write.csv(p_vec, file.path(output_dir, "photosyn_vectorized.csv"), row.names=FALSE)
cat("7.", round(p_vec$ALEAF, 4), "\n")

# 8. fitaci
data(acidata1)
cat("8. acidata1:", nrow(acidata1), "rows\n")
fit_def <- fitaci(acidata1, varnames=list(ALEAF="Photo", Tleaf="Tleaf", Ci="Ci", PPFD="PARi"), Tcorrect=TRUE)
cat("   Default:", fit_def$pars[1,1], fit_def$pars[2,1], fit_def$pars[3,1], fit_def$RMSE, "\n")
write.csv(fit_def$df, file.path(output_dir, "fitaci_default_df.csv"), row.names=FALSE)
write.csv(fit_def$pars, file.path(output_dir, "fitaci_default_pars.csv"))

fit_bi <- fitaci(acidata1, varnames=list(ALEAF="Photo", Tleaf="Tleaf", Ci="Ci", PPFD="PARi"), Tcorrect=TRUE, fitmethod="bilinear")
cat("   Bilinear:", fit_bi$pars[1,1], fit_bi$pars[2,1], fit_bi$pars[3,1], "\n")
write.csv(fit_bi$df, file.path(output_dir, "fitaci_bilinear_df.csv"), row.names=FALSE)
write.csv(fit_bi$pars, file.path(output_dir, "fitaci_bilinear_pars.csv"))

# 9. Onepoint
acidata1$Rd <- 1.3365
fit_op <- fitaci(acidata1, varnames=list(ALEAF="Photo", Tleaf="Tleaf", Ci="Ci", PPFD="PARi", Rd="Rd"), Tcorrect=TRUE, fitmethod="onepoint", useRd=TRUE)
cat("   Onepoint:", fit_op$df$Vcmax[1], fit_op$df$Jmax[1], "\n")
write.csv(data.frame(Vcmax=fit_op$df$Vcmax[1], Jmax=fit_op$df$Jmax[1]), file.path(output_dir, "fitaci_onepoint.csv"), row.names=FALSE)

# 10. FARAO
fr <- FARAO(lambda=0.002, Ca=400, VPD=1)
cat("10. FARAO:", fr$ALEAF, fr$Ci, fr$GS, "\n")
write.csv(fr, file.path(output_dir, "farao_default.csv"), row.names=FALSE)

# 11. PhotosynEB (energy balance coupled)
peb <- PhotosynEB(Tair=25, VPD=1.5, PPFD=1500)
cat("11. PEB Tleaf:", peb$Tleaf, " A:", peb$ALEAF, "\n")
write.csv(peb, file.path(output_dir, "photosyn_eb.csv"), row.names=FALSE)

# 12. FindTleaf
tl <- FindTleaf(GS=0.15, Tair=25, PPFD=1500)
cat("12. FindTleaf:", tl, "\n")

cat("\nDONE\n")
