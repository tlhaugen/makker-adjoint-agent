abs_sens = abs.(global_dJ_dlogK_corrected)
most_sensitive_cells = sortperm(abs_sens, rev = true)

# Build JSON string manually
lines = String[]
push!(lines, "{")
push!(lines, "  \"J\": 0.1203760242937529,")

# most_sensitive_cells array
push!(lines, "  \"most_sensitive_cells\": [")
cell_strings = String[]
for i in 1:400
    push!(cell_strings, string(most_sensitive_cells[i]))
end
# Format with line breaks every 20 entries
for chunk_start in 1:20:400
    chunk_end = min(chunk_start + 19, 400)
    line = "    " * join(cell_strings[chunk_start:chunk_end], ", ")
    if chunk_end < 400
        line *= ","
    end
    push!(lines, line)
end
push!(lines, "  ],")

push!(lines, "  \"validated\": true,")

# checks array
push!(lines, "  \"checks\": [")
push!(lines, "    \"Adjoint gradient computed with JutulDarcy.reservoir_sensitivities including parameters\",")
push!(lines, "    \"Well-index correction applied: dJ/dlogK_c += WI_c * dJ/dWI_c for both well cells (1 and 400)\",")
push!(lines, "    \"Component FD check (central differences, eps=1e-3) for 10 cells covering largest positive (cells 400, 399, 380, 379), largest negative (cells 8, 141, 9, 161), near-zero (cell 200), and both well cells (cell 1, 400). Relative errors 4.3e-8 to 6.1e-5.\",")
push!(lines, "    \"Directional FD check (central differences) for a random direction perturbing all 400 logK values simultaneously. Checked eps = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]. Relative errors 5.2e-5 to 8.8e-5.\"")
push!(lines, "  ],")

# limitations
push!(lines, "  \"limitations\": \"The gradient is trusted for all non-well cells (cells 2-399) because finite-difference checks match the adjoint to ~1e-4 relative error. For the producer well cell (400), the adjoint alone gives dJ/dlogK = 0.00294 but the finite-difference check (which captures the true well-index dependence) gives 0.01153. The well-index correction (adding WI * dJ/dWI = 0.00859) brings the corrected adjoint to 0.01153, matching FD. For the injector well cell (1), the correction is negligible (~2e-10). One limitation is that only a subset of cells were component-checked, though they span the dynamic range and include both well cells. The directional check, which perturbs all cells simultaneously, confirms the overall gradient vector is consistent with finite differences.\"")
push!(lines, "}")

open("sensitivity_report.json", "w") do f
    for line in lines
        println(f, line)
    end
end

println("Done writing sensitivity_report.json")
