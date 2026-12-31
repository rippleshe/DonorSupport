# Compile Elsevier Computational Biology and Chemistry manuscript (main.pdf) and Supplementary Material (supplementary.pdf)
$ErrorActionPreference = "Stop"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $dir
try {
    foreach ($stem in @("main", "supplementary")) {
        if (Test-Path "$stem.tex") {
            Write-Host "=== Compiling Elsevier CBC $stem.tex ===" -ForegroundColor Cyan
            pdflatex -interaction=nonstopmode -halt-on-error "$stem.tex" | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed for $stem.tex" }
            if ((Select-String -Path "$stem.tex" -Pattern '\\bibliography\{' -Quiet) -and (Test-Path "$stem.aux")) {
                bibtex "$stem" | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "bibtex failed for $stem" }
            }
            pdflatex -interaction=nonstopmode -halt-on-error "$stem.tex" | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed for $stem.tex" }
            pdflatex -interaction=nonstopmode -halt-on-error "$stem.tex" | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 3 failed for $stem.tex" }
            if (-not (Test-Path "$stem.pdf")) { throw "$stem.pdf was not created" }

            $warnMatches = Select-String -Path "$stem.log" -Pattern "Undefined|Citation .* undefined|Reference .* undefined|Multiply defined|Overfull \\hbox" -ErrorAction SilentlyContinue
            if ($warnMatches) {
                Write-Host "[WARN] $stem.log diagnostics:" -ForegroundColor Yellow
                $warnMatches | ForEach-Object { Write-Host "  $($_.Line)" }
            } else {
                Write-Host "[CLEAN] Zero undefined refs/citations/overfull boxes in $stem.log" -ForegroundColor Green
            }

            Remove-Item -Force -ErrorAction SilentlyContinue "$stem.aux", "$stem.bbl", "$stem.blg", "$stem.log", "$stem.out", "$stem.spl", "$stem.toc"
            Write-Host "[OK] Built Elsevier CBC $stem.pdf" -ForegroundColor Green
        }
    }
} finally {
    Pop-Location
}
