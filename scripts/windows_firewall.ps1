# Run in an ADMIN PowerShell once.  Opens the server ports on PRIVATE networks only.
# (Make sure Windows marks your Wi-Fi as "Private" in Settings > Network > Wi-Fi > <network>.)
New-NetFirewallRule -DisplayName "Daredevil sonar UDP 9100" -Direction Inbound -Protocol UDP -LocalPort 9100 -Action Allow -Profile Private
New-NetFirewallRule -DisplayName "Daredevil visualiser TCP 8080" -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow -Profile Private
New-NetFirewallRule -DisplayName "Daredevil camera frames TCP 9101" -Direction Inbound -Protocol TCP -LocalPort 9101 -Action Allow -Profile Private
Write-Host "Done. Your PC's IP addresses (enter the Wi-Fi one in the phone app):"
Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike "127.*" } | Format-Table InterfaceAlias, IPAddress
