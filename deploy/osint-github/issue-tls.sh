#!/bin/sh
set -eu
umask 077
# Run once as the operator in the private deployment directory. Existing keys are preserved.
ip=$(tailscale ip -4)
python3 -c 'import ipaddress,sys; assert ipaddress.IPv4Address(sys.argv[1]) in ipaddress.ip_network("100.64.0.0/10")' "$ip"
mkdir -m 700 tls
openssl req -new -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -sha256 -days 3650 \
  -subj '/CN=Agata GitHub private service CA' -addext 'basicConstraints=critical,CA:TRUE,pathlen:0' \
  -addext 'keyUsage=critical,keyCertSign,cRLSign' -keyout tls/ca.key -out tls/ca.crt
openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -sha256 \
  -subj '/CN=Agata GitHub private service' -keyout tls/server.key -out tls/server.csr
printf '%s\n' 'basicConstraints=critical,CA:FALSE' 'keyUsage=critical,digitalSignature' \
  'extendedKeyUsage=serverAuth' "subjectAltName=IP:$ip,IP:127.0.0.1" > tls/server.ext
openssl x509 -req -in tls/server.csr -CA tls/ca.crt -CAkey tls/ca.key -CAcreateserial \
  -days 365 -sha256 -extfile tls/server.ext -out tls/server.crt
openssl verify -CAfile tls/ca.crt -purpose sslserver -verify_ip "$ip" tls/server.crt
setfacl -m u:10001:r tls/server.key tls/server.crt tls/ca.crt
