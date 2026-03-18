# Copyright 2023 Cheng Li
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


def _num_to_string(num, precision=2, divisor=1024):
    if num is None:
        return None
    if num < 0:
        sign = '-'
        num = -num
    else:
        sign = ''
    if num is None:
        return "None"
    if num // divisor**4 > 0:
        return sign + str(round(num / divisor**4, precision)) + " T"
    elif num // divisor**3 > 0:
        return sign + str(round(num / divisor**3, precision)) + " G"
    elif num // divisor**2 > 0:
        return sign + str(round(num / divisor**2, precision)) + " M"
    elif num // divisor > 0:
        return sign + str(round(num / divisor, precision)) + " K"
    else:
        return sign + str(num)


def _latency_to_string(latency_in_s, precision=2):
    """TODO: Implement this function"""
    if latency_in_s is None:
        return None
    if latency_in_s < 0:
        return None
    
    if latency_in_s >= 1:
        return str(round(latency_in_s, precision)) + " s"
    elif latency_in_s >= 1e-3:
        return str(round(latency_in_s * 1e3, precision)) + " ms"
    elif latency_in_s >= 1e-6:
        return str(round(latency_in_s * 1e6, precision)) + " μs"
    elif latency_in_s >= 1e-9:
        return str(round(latency_in_s * 1e9, precision)) + " ns"
    else:
        return str(round(latency_in_s * 1e12, precision)) + " ps"


def within_range(val, target, tolerance):
    return abs(val - target) / target < tolerance
