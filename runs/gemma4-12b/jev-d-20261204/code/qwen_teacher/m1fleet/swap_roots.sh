#!/bin/bash
# Mac (one-off, while SSO is valid): give stopped g6e.2xlarge instances the m1fleet root volume (snapshot of the installed teacher box),
# tag m1fleet=yes, attach the atra-m1-worker instance profile. Old root volumes are kept detached (tag m1-detached-from=<iid>).
set -eu
export AWS_PROFILE=${AWS_PROFILE:-research} AWS_REGION=ap-northeast-1
SNAP=${SNAP:?}; shift 0
aws ec2 wait snapshot-completed --snapshot-ids $SNAP
for ID in "$@"; do
  OLD=$(aws ec2 describe-instances --instance-ids $ID --query 'Reservations[0].Instances[0].BlockDeviceMappings[?DeviceName==`/dev/sda1`].Ebs.VolumeId' --output text)
  AZ=$(aws ec2 describe-instances --instance-ids $ID --query 'Reservations[0].Instances[0].Placement.AvailabilityZone' --output text)
  NEW=$(aws ec2 create-volume --snapshot-id $SNAP --availability-zone $AZ --volume-type gp3 --size 250 \
        --tag-specifications "ResourceType=volume,Tags=[{Key=Name,Value=m1fleet-root-$ID}]" --query VolumeId --output text)
  aws ec2 wait volume-available --volume-ids $NEW
  aws ec2 detach-volume --volume-id $OLD > /dev/null; aws ec2 wait volume-available --volume-ids $OLD
  aws ec2 create-tags --resources $OLD --tags Key=m1-detached-from,Value=$ID
  aws ec2 attach-volume --volume-id $NEW --instance-id $ID --device /dev/sda1 > /dev/null
  aws ec2 modify-instance-attribute --instance-id $ID --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"DeleteOnTermination\":true}}]" || true
  aws ec2 create-tags --resources $ID --tags Key=m1fleet,Value=yes
  aws ec2 associate-iam-instance-profile --instance-id $ID --iam-instance-profile Name=atra-m1-worker > /dev/null
  echo "$ID: root $OLD -> $NEW, tagged, profile associated"
done
