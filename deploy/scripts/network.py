#!/usr/bin/env python3
"""Generate a process-local Fast DDS profile; do not modify robot daemons."""

import argparse
import ipaddress
from pathlib import Path
from xml.sax.saxutils import escape


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--local", required=True, nargs="+")
    p.add_argument("--peer", required=True)
    p.add_argument("--output", default="artifacts/dds.xml")
    args = p.parse_args()
    addresses = ["127.0.0.1"] + [str(ipaddress.IPv4Address(value)) for value in args.local]
    peer = str(ipaddress.IPv4Address(args.peer))
    xml = (
        """<?xml version="1.0" encoding="UTF-8"?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors><transport_descriptor>
    <transport_id>k1_udp</transport_id><type>UDPv4</type>
    <maxInitialPeersRange>64</maxInitialPeersRange>
    <interfaceWhiteList>"""
        + "".join("<address>" + escape(value) + "</address>" for value in addresses)
        + """</interfaceWhiteList>
  </transport_descriptor></transport_descriptors>
  <participant profile_name="k1_mocap" is_default_profile="true"><rtps>
    <userTransports><transport_id>k1_udp</transport_id></userTransports>
    <useBuiltinTransports>false</useBuiltinTransports>
    <builtin><initialPeersList>
      <locator><udpv4><address>"""
        + peer
        + """</address></udpv4></locator>
      <locator><udpv4><address>127.0.0.1</address></udpv4></locator>
    </initialPeersList></builtin>
  </rtps></participant>
</profiles>
"""
    )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(xml)
    print("export RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DOMAIN_ID=0")
    print("unset ROS_LOCALHOST_ONLY ROS_AUTOMATIC_DISCOVERY_RANGE ROS_STATIC_PEERS")
    print("export FASTRTPS_DEFAULT_PROFILES_FILE=" + str(output))


if __name__ == "__main__":
    main()
